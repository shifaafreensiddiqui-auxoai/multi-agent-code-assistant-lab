# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only BigQuery semantic bug-search tool for ``bq-agent``."""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import google.auth
from dotenv import load_dotenv
from google import genai
from google.cloud import bigquery

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
load_dotenv()

logger = logging.getLogger(__name__)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_DATASET = "code_assist_bugs"
_DEFAULT_TABLE = "known_bugs"
_DEFAULT_LOCATION = "us-central1"
_DEFAULT_EMBEDDING_MODEL = "text-embedding-004"
_DEFAULT_TOP_K = 3

_thread_local = threading.local()


def _validate_identifier(value: str, label: str) -> str:
    """Ensure BigQuery project/dataset/table identifiers contain safe characters."""
    cleaned = value.strip()
    if not cleaned or not _IDENTIFIER_RE.match(cleaned):
        raise ValueError(f"Invalid BigQuery {label}: {value!r}")
    return cleaned


def _resolve_project_id() -> str:
    """Resolve the GCP project ID from configuration or Application Default Credentials."""
    project_id = os.getenv("BQ_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    if project_id and project_id.strip():
        return project_id.strip()
    _, adc_project = google.auth.default()
    if not adc_project:
        raise RuntimeError(
            "Unable to determine GCP project ID from BQ_PROJECT_ID, "
            "GOOGLE_CLOUD_PROJECT, or Application Default Credentials."
        )
    return adc_project


def _get_genai_client(project_id: str, location: str) -> genai.Client:
    """Return a thread-local Vertex AI ``genai.Client`` using ADC."""
    cache: dict[tuple[str, str], genai.Client] = (
        getattr(_thread_local, "genai_clients", None) or {}
    )
    _thread_local.genai_clients = cache
    key = (project_id, location)
    if key not in cache:
        cache[key] = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
        )
    return cache[key]


def _get_bq_client(project_id: str, location: str) -> bigquery.Client:
    """Return a thread-local ``bigquery.Client`` using ADC."""
    cache: dict[tuple[str, str], bigquery.Client] = (
        getattr(_thread_local, "bq_clients", None) or {}
    )
    _thread_local.bq_clients = cache
    key = (project_id, location)
    if key not in cache:
        cache[key] = bigquery.Client(project=project_id, location=location)
    return cache[key]


def _embed_query(
    query: str, *, project_id: str, location: str, model: str
) -> list[float]:
    """Embed ``query`` with the configured Vertex AI embedding model."""
    client = _get_genai_client(project_id, location)
    response = client.models.embed_content(
        model=model,
        contents=query,
    )
    if not response.embeddings or not response.embeddings[0].values:
        raise RuntimeError(f"Embedding model {model!r} returned an empty vector.")
    return [float(x) for x in response.embeddings[0].values]


def _search_bigquery(
    query_vector: list[float],
    *,
    project_id: str,
    dataset_id: str,
    table_id: str,
    location: str,
    top_k: int = _DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Run read-only BigQuery ``VECTOR_SEARCH`` with cosine distance."""
    safe_project = _validate_identifier(project_id, "project_id")
    safe_dataset = _validate_identifier(dataset_id, "dataset_id")
    safe_table = _validate_identifier(table_id, "table_id")
    safe_top_k = max(1, int(top_k))

    sql = f"""
    SELECT
      base.bug_id AS bug_id,
      base.title AS title,
      base.description AS description,
      base.resolution AS resolution,
      distance
    FROM
      VECTOR_SEARCH(
        TABLE `{safe_project}.{safe_dataset}.{safe_table}`,
        'description_embedding',
        (SELECT @query_embedding AS description_embedding),
        top_k => {safe_top_k},
        distance_type => 'COSINE'
      )
    ORDER BY distance ASC
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter(
                "query_embedding",
                "FLOAT64",
                query_vector,
            )
        ]
    )
    client = _get_bq_client(safe_project, location)
    query_job = client.query(sql, job_config=job_config, location=location)
    rows = list(query_job.result())

    matches: list[dict[str, Any]] = []
    for row in rows:
        matches.append(
            {
                "bug_id": str(row["bug_id"]),
                "title": str(row["title"]),
                "description": str(row["description"]),
                "resolution": str(row["resolution"]),
                "distance": float(row["distance"]),
            }
        )
    matches.sort(key=lambda item: item["distance"])
    return matches


def find_similar_bugs(query: str) -> str:
    """Search the internal BigQuery bug database for similar past engineering incidents.

    Embeds the free-text problem description with ``text-embedding-004`` and runs
    a cosine ``VECTOR_SEARCH`` against ``code_assist_bugs.known_bugs``, returning up
    to the top 3 closest incidents ordered by ascending cosine distance.

    Args:
        query: Free-text software problem description (exception, stack-trace
            tokens, language/framework, and symptom).

    Returns:
        Formatted string containing ``bug_id``, ``title``, ``description``,
        ``resolution``, and cosine ``distance`` for each match; a clear
        "No similar bugs found" message when the query is empty or the table
        yields no matches; or a graceful degradation message if the embedding or
        BigQuery service is unavailable.
    """
    if not query or not query.strip():
        return "No similar bugs found: query must be a non-empty problem description."

    cleaned_query = query.strip()

    try:
        project_id = _resolve_project_id()
        dataset_id = os.getenv("BQ_DATASET", _DEFAULT_DATASET)
        table_id = os.getenv("BQ_TABLE", _DEFAULT_TABLE)
        bq_location = os.getenv("BQ_LOCATION", _DEFAULT_LOCATION)
        embedding_location = os.getenv("EMBEDDING_LOCATION", bq_location)
        embedding_model = os.getenv("EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL)
        top_k = int(os.getenv("BQ_TOP_K", str(_DEFAULT_TOP_K)))
    except Exception as exc:
        logger.warning("Bug search configuration error: %s", exc)
        return (
            "Bug database search is temporarily unavailable due to a "
            f"configuration error: {exc}"
        )

    try:
        query_vector = _embed_query(
            cleaned_query,
            project_id=project_id,
            location=embedding_location,
            model=embedding_model,
        )
    except Exception as exc:
        logger.warning("Failed to embed bug search query: %s", exc)
        return (
            "Bug database search is temporarily unavailable: could not generate "
            f"query embedding ({type(exc).__name__}: {exc})."
        )

    try:
        matches = _search_bigquery(
            query_vector,
            project_id=project_id,
            dataset_id=dataset_id,
            table_id=table_id,
            location=bq_location,
            top_k=top_k,
        )
    except Exception as exc:
        logger.warning("BigQuery VECTOR_SEARCH failed: %s", exc)
        return (
            "Bug database search is temporarily unavailable: BigQuery vector "
            f"search failed ({type(exc).__name__}: {exc})."
        )

    if not matches:
        return "No similar bugs found in the internal bug database."

    max_distance_env = os.getenv("BQ_MAX_COSINE_DISTANCE")
    if max_distance_env is not None:
        try:
            max_distance = float(max_distance_env)
            matches = [m for m in matches if m["distance"] <= max_distance]
        except ValueError:
            logger.warning(
                "Ignoring invalid BQ_MAX_COSINE_DISTANCE=%r", max_distance_env
            )
        if not matches:
            return "No similar bugs found in the internal bug database."

    lines = [
        f"Found {len(matches)} candidate incident(s) (ordered by ascending cosine distance; lower = closer semantic match):"
    ]
    for idx, match in enumerate(matches, start=1):
        lines.append(
            f"\n[{idx}] bug_id: {match['bug_id']} | cosine_distance: {match['distance']:.4f}\n"
            f"title: {match['title']}\n"
            f"description: {match['description']}\n"
            f"resolution: {match['resolution']}"
        )
    return "\n".join(lines)

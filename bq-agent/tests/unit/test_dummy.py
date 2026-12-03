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

"""Unit tests for ``bq-agent`` tools, configuration, and A2A agent card."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import tools
from app.tools import find_similar_bugs


def test_find_similar_bugs_signature() -> None:
    """Verify exact signature find_similar_bugs(query: str) -> str."""
    sig = inspect.signature(find_similar_bugs)
    params = list(sig.parameters.values())
    assert len(params) == 1
    assert params[0].name == "query"


def test_empty_query_returns_no_similar_bugs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty or whitespace queries return a clear message without calling GCP APIs."""
    genai_called = False
    bq_called = False

    def _fail_genai(*args: object, **kwargs: object) -> None:
        nonlocal genai_called
        genai_called = True
        raise AssertionError("genai client should not be called on empty query")

    def _fail_bq(*args: object, **kwargs: object) -> None:
        nonlocal bq_called
        bq_called = True
        raise AssertionError("BigQuery client should not be called on empty query")

    monkeypatch.setattr(tools, "_get_genai_client", _fail_genai)
    monkeypatch.setattr(tools, "_get_bq_client", _fail_bq)

    res = find_similar_bugs("   ")
    assert isinstance(res, str)
    assert "no similar bugs found" in res.lower()
    assert not genai_called
    assert not bq_called


def test_find_similar_bugs_formats_and_orders_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid vector search formats bug_id, title, description, resolution, and cosine distance."""
    monkeypatch.setenv("BQ_PROJECT_ID", "test-proj")
    monkeypatch.setenv("BQ_DATASET", "code_assist_bugs")
    monkeypatch.setenv("BQ_TABLE", "known_bugs")
    monkeypatch.setenv("BQ_LOCATION", "us-central1")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-004")

    mock_genai = MagicMock()
    mock_genai.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.1] * 768)]
    )

    captured_sql: list[str] = []
    captured_config: list[object] = []
    captured_location: list[str] = []

    mock_bq = MagicMock()

    def _fake_query(sql: str, job_config: object, location: str) -> MagicMock:
        captured_sql.append(sql)
        captured_config.append(job_config)
        captured_location.append(location)
        job = MagicMock()
        # Intentionally out of order to verify ascending distance sort
        job.result.return_value = [
            {
                "bug_id": "BUG-1012",
                "title": "422 Unprocessable Entity",
                "description": "Schema validation failed.",
                "resolution": "Fix request payload.",
                "distance": 0.3661,
            },
            {
                "bug_id": "BUG-1001",
                "title": "FastAPI service returns 500 on startup after dependency bump",
                "description": "Pydantic v1 to v2 migration failure.",
                "resolution": "Migrate models to ConfigDict and model_rebuild().",
                "distance": 0.1359,
            },
        ]
        return job

    mock_bq.query.side_effect = _fake_query

    monkeypatch.setattr(tools, "_get_genai_client", lambda p, loc: mock_genai)
    monkeypatch.setattr(tools, "_get_bq_client", lambda p, loc: mock_bq)

    output = find_similar_bugs("FastAPI 500 on startup after pydantic upgrade")

    assert "BUG-1001" in output
    assert "BUG-1012" in output
    assert "0.1359" in output
    assert "Migrate models to ConfigDict" in output
    assert output.index("BUG-1001") < output.index("BUG-1012")

    mock_genai.models.embed_content.assert_called_once_with(
        model="text-embedding-004",
        contents="FastAPI 500 on startup after pydantic upgrade",
    )
    assert len(captured_sql) == 1
    assert "VECTOR_SEARCH" in captured_sql[0]
    assert "COSINE" in captured_sql[0]
    assert "top_k => 3" in captured_sql[0]
    assert "test-proj.code_assist_bugs.known_bugs" in captured_sql[0]
    assert captured_location == ["us-central1"]


def test_find_similar_bugs_empty_table_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When BigQuery returns zero rows, return a clear 'no similar bugs found' string."""
    monkeypatch.setenv("BQ_PROJECT_ID", "test-proj")

    mock_genai = MagicMock()
    mock_genai.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.2] * 768)]
    )

    mock_bq = MagicMock()
    mock_job = MagicMock()
    mock_job.result.return_value = []
    mock_bq.query.return_value = mock_job

    monkeypatch.setattr(tools, "_get_genai_client", lambda p, loc: mock_genai)
    monkeypatch.setattr(tools, "_get_bq_client", lambda p, loc: mock_bq)

    output = find_similar_bugs("unmatched query")
    assert "no similar bugs found" in output.lower()


def test_find_similar_bugs_embedding_error_degrades_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embedding failure returns a graceful degradation message and never raises."""
    monkeypatch.setenv("BQ_PROJECT_ID", "test-proj")

    mock_genai = MagicMock()
    mock_genai.models.embed_content.side_effect = RuntimeError("Vertex quota exceeded")
    monkeypatch.setattr(tools, "_get_genai_client", lambda p, loc: mock_genai)

    output = find_similar_bugs("some crash")
    assert isinstance(output, str)
    assert "temporarily unavailable" in output.lower()


def test_find_similar_bugs_bigquery_error_degrades_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BigQuery failure returns a graceful degradation message and never raises."""
    monkeypatch.setenv("BQ_PROJECT_ID", "test-proj")

    mock_genai = MagicMock()
    mock_genai.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[0.3] * 768)]
    )
    mock_bq = MagicMock()
    mock_bq.query.side_effect = RuntimeError("BigQuery 503 Service Unavailable")

    monkeypatch.setattr(tools, "_get_genai_client", lambda p, loc: mock_genai)
    monkeypatch.setattr(tools, "_get_bq_client", lambda p, loc: mock_bq)

    output = find_similar_bugs("some crash")
    assert isinstance(output, str)
    assert "temporarily unavailable" in output.lower()


def test_agent_and_a2a_card_single_skill_and_public_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify root_agent/app exports and A2A agent card single skill + reachable URL."""
    monkeypatch.setenv("APP_URL", "http://203.0.113.42:8080")
    monkeypatch.setenv("MODEL", "gemini-3.5-flash")

    import app.fast_api_app as fast_api_module
    from app.agent import app as adk_app
    from app.agent import root_agent

    assert root_agent.name == "bq_agent"
    assert adk_app.name == "app"

    # Build a fresh FastAPI instance so lifespan picks up monkeypatched APP_URL
    from fastapi import FastAPI

    test_app = FastAPI(lifespan=fast_api_module.lifespan)
    with TestClient(test_app) as client:
        for path in (
            "/a2a/app/.well-known/agent-card.json",
            "/.well-known/agent-card.json",
        ):
            resp = client.get(path)
            assert resp.status_code == 200, f"Failed GET {path}: {resp.text}"
            card = resp.json()
            skills = card.get("skills", [])
            assert len(skills) == 1, f"Expected single A2A skill, got: {skills}"
            skill = skills[0]
            assert skill.get("examples"), (
                "Expected representative example query on skill"
            )
            assert any("FastAPI" in ex for ex in skill["examples"])

            interfaces = card.get("supportedInterfaces", [])
            assert any(
                i.get("url") == "http://203.0.113.42:8080/a2a/app" for i in interfaces
            ), f"Expected reachable APP_URL in supportedInterfaces, got: {interfaces}"

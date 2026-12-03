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

"""Bug Database specialist agent (``bq-agent``)."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from app.tools import find_similar_bugs

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
load_dotenv()

MODEL = os.environ["MODEL"]

INSTRUCTION = """You are an internal Bug Database specialist agent that answers one question well:
"Have we seen this software problem before, and how was it fixed?"

Rules:
1. For every reported software problem, error message, stack trace, or symptom, ALWAYS call `find_similar_bugs` with a focused description of the problem (exception type, key stack-trace terms, language/framework, and symptom). If the user asks about multiple distinct problems, call `find_similar_bugs` separately for each problem.
2. Inspect the candidate incidents and their `cosine_distance` values returned by `find_similar_bugs` (lower cosine distance means stronger similarity; candidates with high cosine distance above ~0.55 or describing an unrelated failure mode are not matches).
3. Summarize ONLY the genuinely matching incidents and their concrete resolutions from the tool output, explicitly citing every `bug_id` used (for example, `BUG-1001`). Be concise and practical.
4. Stay strictly grounded in what `find_similar_bugs` returns. NEVER invent, guess, or extrapolate `bug_id` identifiers, incident titles, symptoms, or fixes from general knowledge.
5. If `find_similar_bugs` returns no similar bugs, if none of the returned candidates actually match the reported problem, or if the bug database is temporarily unavailable, state that plainly and do not fabricate any incident or resolution.
"""

root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="bq_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    description=(
        "Performs semantic search over the internal BigQuery database of past "
        "engineering incidents and returns similar bugs with their bug_id and "
        "concrete resolution."
    ),
    instruction=INSTRUCTION,
    tools=[find_similar_bugs],
)

app = App(
    root_agent=root_agent,
    name="app",
)

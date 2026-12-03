# bq-agent

Standalone **Bug Database** specialist agent built on **ADK (Python)** with `agents-cli` (`1.17.0`) and exposed over **A2A** on **GKE**.

Given a software error, stack trace, or symptom, `bq-agent` embeds the query with `text-embedding-004` (768 dimensions, `us-central1`) and runs a read-only cosine `VECTOR_SEARCH` (`top_k => 3`) against `code_assist_bugs.known_bugs` in BigQuery, returning grounded resolutions citing each matching `bug_id`.

## Configuration

Copy `.env.example` to `.env`:

| Variable | Default / Example | Description |
| --- | --- | --- |
| `GOOGLE_GENAI_USE_ENTERPRISE` | `true` | Route Gemini calls through Vertex AI with ADC |
| `GOOGLE_CLOUD_PROJECT` | `<project-id>` | GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | `global` | Gemini model serving endpoint |
| `MODEL` | `gemini-3.5-flash` | Gemini model ID (loaded from config, never hardcoded) |
| `BQ_PROJECT_ID` | `<project-id>` | Project hosting `code_assist_bugs.known_bugs` |
| `BQ_DATASET` | `code_assist_bugs` | BigQuery dataset |
| `BQ_TABLE` | `known_bugs` | BigQuery table |
| `BQ_LOCATION` | `us-central1` | BigQuery job & table region |
| `EMBEDDING_MODEL` | `text-embedding-004` | Embedding model matching stored 768-dim vectors |
| `EMBEDDING_LOCATION` | `us-central1` | Vertex AI region for query embeddings |
| `APP_URL` | `http://<EXTERNAL_IP>:8080` | Public base URL advertised in the A2A agent card |

## A2A Interface

- **Agent card:** `{APP_URL}/a2a/app/.well-known/agent-card.json` (also served at `{APP_URL}/.well-known/agent-card.json`)
- **JSON-RPC endpoint:** `{APP_URL}/a2a/app`
- **Skill:** `semantic_bug_search` (*Semantic Bug Database Search*), example query: `"FastAPI returns a 500 on startup after a dependency bump."`
- **GKE Service Identity:** Workload Identity bound to `bq-agent-app@<project-id>.iam.gserviceaccount.com` with `roles/bigquery.jobUser` and `roles/bigquery.dataViewer` behind an external GKE `LoadBalancer`.

## Project Structure

```
bq-agent/
├── app/         # Core agent code
│   ├── agent.py               # Main agent logic
│   ├── fast_api_app.py        # FastAPI Backend server
│   └── app_utils/             # App utilities and helpers
├── tests/                     # Unit, integration, and load tests
├── GEMINI.md                  # AI-assisted development guide
└── pyproject.toml             # Project dependencies
```

> 💡 **Tip:** Use [Antigravity CLI](https://antigravity.google/) for AI-assisted development - project context is pre-configured in `GEMINI.md`.

## Requirements

Before you begin, ensure you have:
- **uv**: Python package manager (used for all dependency management in this project) - [Install](https://docs.astral.sh/uv/getting-started/installation/) ([add packages](https://docs.astral.sh/uv/concepts/dependencies/) with `uv add <package>`)
- **agents-cli**: Agents CLI - Install with `uv tool install google-agents-cli`
- **Google Cloud SDK**: For GCP services - [Install](https://cloud.google.com/sdk/docs/install)


## Quick Start

Install `agents-cli` and its skills if not already installed:

```bash
uvx google-agents-cli setup
```

Install required packages:

```bash
agents-cli install
```

Test the agent with a local web server:

```bash
agents-cli playground
```

You can also use features from the [ADK](https://adk.dev/) CLI with `uv run adk`.

## Commands

| Command              | Description                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------- |
| `agents-cli install` | Install dependencies using uv                                                         |
| `agents-cli playground` | Launch local development environment                                                  |
| `agents-cli lint`    | Run code quality checks                                                               |
| `agents-cli eval`    | Evaluate agent behavior (generate, grade, analyze, and more — see `agents-cli eval --help`) |
| `uv run pytest tests/unit tests/integration` | Run unit and integration tests                                                        |
| `agents-cli deploy`  | Deploy agent to GKE                                                                   || [A2A Inspector](https://github.com/a2aproject/a2a-inspector) | Launch A2A Protocol Inspector                                                        |

## 🛠️ Project Management

| Command | What It Does |
|---------|--------------|
| `agents-cli scaffold enhance` | Add CI/CD pipelines and Terraform infrastructure |
| `agents-cli infra cicd` | One-command setup of entire CI/CD pipeline + infrastructure |
| `agents-cli scaffold upgrade` | Auto-upgrade to latest version while preserving customizations |

---

## Development

Edit your agent logic in `app/agent.py` and test with `agents-cli playground` - it auto-reloads on save.

## Deployment

```bash
gcloud config set project <your-project-id>
agents-cli deploy
```

To add CI/CD and Terraform, run `agents-cli scaffold enhance`.
To set up your production infrastructure, run `agents-cli infra cicd`.

## Observability

Built-in telemetry exports to Cloud Trace, BigQuery, and Cloud Logging.

## A2A Inspector

This agent supports the [A2A Protocol](https://a2a-protocol.org/). Use the [A2A Inspector](https://github.com/a2aproject/a2a-inspector) to test interoperability.
See the [A2A Inspector docs](https://github.com/a2aproject/a2a-inspector) for details.

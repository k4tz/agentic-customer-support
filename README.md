# Agentic Customer Support

A bounded customer-support investigation workflow built with FastAPI, LangGraph, LangChain, and Pydantic. It classifies tickets, plans evidence retrieval, drafts cited responses, reviews its work, and routes proposed actions through deterministic risk controls.

## Features

- Structured model calls for classification, extraction, planning, drafting, and review.
- Bounded reinvestigation with iteration, tool-call, model-call, evidence, token, and output limits.
- Separate customer-data and business-knowledge contracts with shared evidence provenance.
- Deterministic minimum-risk policy, action allowlisting, and idempotent execution.
- Model and knowledge-response caching with configurable TTL and size limits.
- LangGraph checkpoints plus application run records and ordered audit events.
- Local OpenAI-compatible model support and OpenAI configuration through the same model integration.
- Deterministic SQLite, Markdown, and mock-action reference implementations for development and testing.

Architecture, integration boundaries, service and monolith deployment shapes, module ownership, contracts, control vectors, caching, persistence, and extension guidance are documented in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible model endpoint for application runs

The automated tests inject a scripted model and do not require a running model server.

## Setup

```powershell
uv sync
cp .env.example .env
uv run python scripts/seed_data.py
```

Configure `.env` for a local OpenAI-compatible server:

```dotenv
MODEL_PROVIDER=local
MODEL_NAME=<server-model-id>
MODEL_BASE_URL=http://127.0.0.1:8080/v1
MODEL_API_KEY=local-development-key
MODEL_STRUCTURED_METHOD=json_schema
```

For OpenAI, set `MODEL_PROVIDER=openai`, provide `MODEL_NAME` and `MODEL_API_KEY`, and leave `MODEL_BASE_URL` empty. See [.env.example](.env.example) for workflow budgets, cache controls, output limits, and reference-adapter settings.

## Run

Run the seeded duplicate-charge example:

```powershell
uv run python scripts/run_demo.py
```

Start the API:

```powershell
uv run uvicorn support_agent.api.app:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/tickets/investigate` | Execute a ticket investigation |
| `GET` | `/runs/{run_id}` | Read a completed run and budget usage |
| `GET` | `/runs/{run_id}/events` | Read ordered audit events |
| `GET` | `/health` | Read configuration and service health |

## Tests

```powershell
uv run pytest
```

On restricted Windows environments where the global uv cache is inaccessible:

```powershell
python -m uv run --no-cache --no-sync pytest -q --basetemp .pytest-tmp
```

## Reference implementations

The repository includes deterministic SQLite customer data, versioned Markdown knowledge, SQLite cache/audit storage, and mock-only actions. Applications should select database, knowledge/search, cache, audit, checkpoint, and action implementations according to their requirements while satisfying the contracts defined in `src/support_agent/domain/contracts.py`.

## Documentation

- [Architecture and integration guide](docs/PROJECT_GUIDE.md)
- [Configuration reference](.env.example)

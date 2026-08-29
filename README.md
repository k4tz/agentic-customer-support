# Agentic Customer Support

A bounded customer-support investigation workflow built with FastAPI, LangGraph, LangChain, and Pydantic. It classifies tickets, plans evidence retrieval, drafts cited responses, reviews its work, and routes proposed actions through deterministic risk controls.

## Features

- Four-way model routing for conversational replies, investigation-required requests, missing-information prompts, and out-of-scope requests.
- A deterministic scope guardrail that refuses unrelated coding, mathematics, general-knowledge, creative, and instruction-override requests without generating an answer.
- Structured model calls for classification, extraction, planning, drafting, and review.
- Bounded reinvestigation with iteration, tool-call, model-call, evidence, token, and output limits.
- Separate customer-data and business-knowledge contracts with shared evidence provenance.
- Deterministic minimum-risk policy, action allowlisting, and idempotent execution.
- Model and knowledge-response caching with configurable TTL and size limits.
- SSE delivery for fixed progress updates and the final typed result.
- LangGraph checkpoints plus application run records and ordered audit events.
- Local OpenAI-compatible model support and OpenAI configuration through the same model integration.
- Persisted FAISS semantic retrieval seeded from versioned Markdown guidance.
- Deterministic SQLite and mock-action reference implementations for development and testing.
- Optional LangSmith graph/model tracing with per-run tags and correlation metadata.
- A 27-case labeled evaluation dataset and live-model evaluation runner.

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
uv run python scripts/seed_knowledge.py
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

To send LangGraph and nested model traces to LangSmith, set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and optionally `LANGSMITH_PROJECT`. Tracing is disabled by default because traces may contain ticket, evidence, prompt, and response data; enable it only under the host application's data-handling and retention policy.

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
| `POST` | `/tickets/investigate` | Execute one investigation; returns JSON by default or SSE when `Accept: text/event-stream` is sent |
| `GET` | `/runs/{run_id}` | Read a completed run and budget usage |
| `GET` | `/runs/{run_id}/events` | Read ordered audit events |
| `GET` | `/health` | Read configuration and service health |

The request body is identical for both response modes. A client calls the endpoint once: omit the `Accept` header (or request `application/json`) for a completed JSON response, or send `Accept: text/event-stream` to receive `progress` events followed by one terminal `result` or `error` event. This is a streamed HTTP response for the same synchronous run, not a separate background job.

## Tests

```powershell
uv run pytest
```

On restricted Windows environments where the global uv cache is inaccessible:

```powershell
python -m uv run --no-cache --no-sync pytest -q --basetemp .pytest-tmp
```

Run selected labeled cases against the configured live model:

```powershell
uv run python scripts/run_evals.py --case conv_greeting --case missing_duplicate_identity --case duplicate_low_value
```

Use `--limit`, repeat `--case`, or provide `--output <path>` to control an evaluation run.

## Reference implementations

The repository includes deterministic SQLite customer data, a trusted local FAISS index built from versioned Markdown knowledge, SQLite cache/audit storage, and mock actions. Applications should select database, knowledge/search, cache, audit, checkpoint, and action implementations according to their requirements while satisfying the contracts defined in `src/support_agent/domain/contracts.py`.

The application currently records mock actions. Integrated applications should map approved outcomes to their existing response, ticketing, email, escalation, refund, or CRM strategies through `ActionGateway`. A human escalation is terminal for this workflow: create a support ticket, tell the customer that support will continue over email, and hand the investigation summary and evidence to the support team. Ticket creation may be synchronous or asynchronous according to the host architecture.

## Documentation

- [Architecture and integration guide](docs/PROJECT_GUIDE.md)
- [Configuration reference](.env.example)
- [Evaluation dataset](evals/README.md)

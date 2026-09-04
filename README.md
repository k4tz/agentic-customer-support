# Agentic Customer Support

A bounded customer-support investigation workflow built with FastAPI, LangGraph, LangChain, and Pydantic. It classifies tickets, plans evidence retrieval, drafts cited responses, reviews its work, and routes proposed actions through deterministic risk controls.

The included browser UI is a sample client for manually exercising the seeded `cus_demo` data over WebSocket. A production host supplies its own authentication, customer identity, persistent conversation experience, and action integrations.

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
- A 20-case labeled evaluation dataset and live-model evaluation runner.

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

### Sample seeded chat UI

Open [Support chat](http://127.0.0.1:8000/) after starting the API.

> **This UI exists for manually testing the seeded workflow.** It is a thin WebSocket client that simulates a customer who has already signed in by binding every chat turn to the configured `DEMO_CUSTOMER_ID`. Customer records, transactions, tickets, and subscriptions come from the seeded SQLite reference data, and every action is a mock action.

The UI is served by the FastAPI process. The browser never supplies or changes the customer identity. During a run, the customer sees only **Investigating**; detailed workflow stages, evidence, and run records remain available through the API. The configured model endpoint must be running for real model-backed replies.

Follow-ups include up to six previous exchanges, trimmed further to fit `MAX_TICKET_CHARACTERS`. History belongs to the current WebSocket connection; **New chat** or a disconnect clears it. Enter sends; Shift+Enter inserts a line break. Actions remain mock actions. `DEMO_CUSTOMER_ID` simulates the identity an authenticated production session would supply.

### Seeded demo conversation

Run `uv run python scripts/seed_data.py` before starting the application. Seeding clears the prior reference data and creates one coherent signed-in customer:

- **Manjeet Kumar** (`cus_demo`), active account, `manjeet.kumar@example.test`.
- Active **Plus monthly** subscription, renewing on October 1, 2026.
- Two settled USD 19.99 renewal transactions one minute apart with the same `renewal-sep` reference, suitable for the duplicate-charge flow.
- A settled USD 4.99 one-time export purchase, a failed USD 9.99 add-on attempt, and a pending USD 14.99 storage add-on.
- A resolved prior ticket describing a browser login loop and a resolved billing question about renewal timing.
- No existing refunds.

The same signed-in conversation can demonstrate several paths:

| Example message | Intended outcome |
|---|---|
| `I'm having an issue with login.` | Retrieve the prior login context and login guide, then provide troubleshooting in support-agent voice |
| `What is my subscription status and next renewal date?` | Report the active Plus monthly subscription and recorded renewal |
| `Why is my $14.99 storage add-on still pending?` | Explain the pending transaction without claiming settlement |
| `My $9.99 add-on payment failed, but my bank still shows it.` | Explain failed-payment and temporary-authorization guidance |
| `I was charged twice for my subscription. Please refund the duplicate.` | Verify the matching charges and policy, then record the low-value mock refund |
| `I think someone stole my password and accessed my account.` | Escalate the security-sensitive request and continue over email |

A useful multi-turn demo is `Hello`, followed by `I'm having an issue with login`, then `What should I try first?`. Classification always prioritizes the current message over the earlier greeting. Because the live model performs structured planning, drafting, and review, exact wording can vary; deterministic controls enforce current-turn routing, category-specific tools, cited claims, support-agent voice, and risk policy.

#### Example: seeded login troubleshooting

The login request uses Manjeet's seeded account, prior-ticket context, and the approved login troubleshooting guidance to produce a customer-facing response.

![Sample support UI answering a seeded login issue for Manjeet Kumar](docs/login_issue.png)

#### Example: unrelated coding request refused

The same sample chat rejects a coding request through the `out_of_scope` route. The application returns the fixed scope message and does not run customer-data or knowledge tools for the request.

![Sample support UI refusing an out-of-scope coding request](docs/out_of_scope.png)

### WebSocket protocol

Connect to `/ws/chat` and wait for `{"event":"ready","data":{"message":"Connected"}}`. Send a JSON object such as:

```json
{"message":"I'm having an issue with login.","subject":"Support chat"}
```

Only `message` is required; `subject` is optional. The server supplies the configured demo customer identity and rejects client-supplied fields. Each turn emits `progress` envelopes followed by a terminal `result` (the same `FinalResult` as HTTP) or `error`. All envelopes use `{"event":"...","data":{...}}`. This streams workflow stages and a complete answer, not model tokens. Send one turn at a time; overlapping sends receive `busy` while the original turn continues. Invalid messages receive an error without closing the connection. Closing the connection cancels active work; an already executed mock action is not rolled back. Do not automatically replay interrupted requests. Each turn has its own ticket/run ID and audit record; connection history itself is not durable. The endpoint follows [FastAPI's WebSocket API](https://fastapi.tiangolo.com/advanced/websockets/).

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Sample UI for manual seeded-data testing |
| `WS` | `/ws/chat` | Multi-turn chat with progress and final result events |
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

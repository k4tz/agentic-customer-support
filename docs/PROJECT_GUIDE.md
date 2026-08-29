# Agentic Customer Support: Architecture and Control Guide

## 1. System purpose

This project is a contract-driven support-investigation workflow, not an unconstrained autonomous agent. LangGraph makes routing and state transitions explicit. Domain services enforce evidence, risk, action, and budget rules independently of infrastructure providers.

SQLite, a trusted local FAISS index seeded from versioned Markdown, and mock action handlers form the checked-in **reference data/action stack**. They provide reproducible customer facts, semantic knowledge retrieval, and side-effect simulations; they do not prescribe the deployed database, vector store, search platform, cache, audit store, or action systems. Each application should select and configure those systems according to its business data model, retrieval quality, freshness, scale, tenancy, retention, latency, and operational requirements. Every selected implementation must satisfy the corresponding application contract, return the workflow’s typed domain and evidence models with intact provenance, honor the identity and scope supplied by the host, and contain provider-specific schemas, queries, scores, and SDK objects inside its adapter. Cognitive nodes use a real structured chat-model integration. Tests inject a scripted model double so the graph can be verified without a running provider; application execution uses either a local OpenAI-compatible endpoint or OpenAI.

The system answers two different questions through separate contracts:

- Customer data: **what happened to this customer?**
- Business knowledge: **what does policy say should happen?**

Both adapters return `EvidenceItem`; downstream code never handles SQL rows or knowledge-store-native objects.

## 2. Overall architecture

```mermaid
flowchart TD
    API[FastAPI intake] --> G[LangGraph StateGraph]
    G --> CE[model: classify + extract + route]
    CE -->|conversational| CR[direct conversational response]
    CE -->|out_of_scope| OS[fixed application refusal]
    CE -->|missing_information| MI[request required fields]
    CE -->|investigation_required| P[model: investigation plan]
    P --> R[bounded retrieval]
    R --> CD[CustomerDataRepository]
    R --> CK[CachedKnowledgeRepository]
    CK --> K[FAISS KnowledgeRepository]
    CK --> C[(CacheRepository\nreference: SQLite TTL)]
    CD --> DB[(CustomerDataRepository\nreference: SQLite)]
    R --> F[evidence fusion + rerank]
    F --> D[model: cited draft]
    D --> RV[model: independent review]
    RV -->|targeted reinvestigation| P
    CR --> RP[deterministic risk policy]
    OS --> RP
    MI --> RP
    RV -->|pass or escalate| RP
    RP -->|low| A[allowlisted ActionGateway\nreference: mock action]
    RP -->|medium/high| E[escalation\nreference: mock escalation]
    A --> AUD[(run + append-only audit)]
    E --> AUD
```

### Runtime layers

1. **Delivery** validates HTTP input and exposes typed results.
2. **LangGraph orchestration** owns node order, conditional routing, thread-scoped checkpoints, and recursion limits.
3. **Cognitive model nodes** own typed classification/extraction, planning, drafting, and review through `ModelGateway`.
4. **Ports/contracts** define customer data, knowledge, action, audit, and cache behavior.
5. **Adapters** implement the ports. The reference adapters own SQLite, trusted Markdown-to-FAISS indexing, deterministic reference embeddings, TTL caching, and mock action details; operational adapters can replace them independently.
6. **Configuration** fixes budgets and provider selections before a run begins.

## 3. End-to-end lifecycle

1. `POST /tickets/investigate` validates `TicketInput`.
2. `SupportWorkflow.run` allocates a unique run/thread ID and persists the fixed budget snapshot.
3. LangGraph invokes `intake` and records model/output controls in the audit stream.
4. `classify_extract` invokes the configured model and emits a validated route plus classification and extraction data.
5. `conversational` returns the model's bounded greeting, thanks, farewell, or capability response without repository access.
6. `out_of_scope` rejects coding, mathematics, general-knowledge, creative, role-play, and instruction-override requests with a fixed application response. The classifier selects the route, but it cannot author the response; no repository, planning, drafting, or review call occurs.
7. `missing_information` asks only for the identifiers or details required to investigate; it also performs no repository access.
8. `investigation_required` continues to `plan`, which selects only allowlisted domain operations. The model never receives arbitrary SQL access.
9. `retrieve` enforces tool-call and result-count ceilings. Knowledge reads use cached FAISS semantic search.
10. Evidence is deduplicated, reranked, and truncated to both item and character ceilings.
11. `draft` invokes the model for a customer response, internal rationale, cited claims, unresolved questions, and a proposed action.
12. `review` independently checks support, citations, policy, contradictions, and request coverage. An `investigate` decision routes back to planning with the prior review and current evidence.
13. Reinvestigation stops on pass, escalation, model/tool/iteration limits, repeated queries, or lack of new evidence.
14. `risk` applies deterministic policy to the reviewed model proposal. The model cannot lower this risk floor.
15. `act` invokes an allowlisted action through `ActionGateway`. The reference gateway records mock actions only; high-risk and unsupported cases become reference mock escalations.
16. `finalize` bounds response size, persists the typed result, and leaves ordered events available through the audit API.

## 4. LangGraph design

The graph is built in `workflow/graph.py` with `StateGraph(GraphState)`. Its nodes are:

| Node | Responsibility | Route/output |
|---|---|---|
| `intake` | Audit immutable controls and identity presence | `classify_extract` |
| `classify_extract` | Typed category, intent, keywords, missing fields | conditional edge |
| `conversational` | Return a simple direct response with no retrieval | `risk` |
| `out_of_scope` | Return the fixed application refusal with no retrieval or generative answer | `risk` |
| `missing_information` | Ask for required identifiers/details with no retrieval | `risk` |
| `plan` | Select allowlisted domain queries | `retrieve` |
| `retrieve` | Budgeted tools, cache accounting, evidence bounding | `draft` |
| `draft` | Structured evidence-grounded response and action proposal | `review` |
| `review` | Independent structured review and targeted next question | `plan` or `risk` |
| `risk` | Minimum-risk rules and action allowlist | `act` |
| `act` | Idempotent mock action or escalation | `finalize` |
| `finalize` | Output bounding and durable final run | `END` |

Every invocation supplies `thread_id=run_id`. The reference stack uses `InMemorySaver` for process-local LangGraph checkpoints. It enables state inspection during the process but is not restart-durable. The reference audit adapter persists `workflow_runs` and `audit_events` in SQLite. An integration that needs restart recovery should select a durable saver appropriate to its infrastructure—for example `PostgresSaver`—and retain the audit repository because execution checkpoints and business audit records serve different purposes.

## 5. Integration boundaries and deployment shapes

The workflow is an application component with explicit inbound and outbound boundaries. It can run as an independently deployed service or as an in-process module without changing graph nodes or domain rules.

### What the workflow owns

- Ticket investigation state and LangGraph routing.
- Model-backed classification, extraction, planning, drafting, and review.
- Allowlisted repository operations and bounded evidence passed to the model.
- Evidence provenance, citation validation, progress detection, and investigation budgets.
- Deterministic minimum-risk policy and reconciliation of consequential action parameters against authoritative evidence.
- Action idempotency keys, workflow outcomes, run summaries, and node/tool/model audit events.

### What the host application owns

- Authentication, authorization, tenant resolution, and caller identity.
- API gateway concerns such as request quotas, rate limiting, network policy, and public API versioning.
- The upstream ticket lifecycle, customer communication channel, and operator experience.
- Selecting and operating concrete databases, search/vector stores, caches, model endpoints, checkpoint stores, and action systems.
- Secrets, data classification, retention, compliance policy, deployment, and platform telemetry.

The host must pass already-authorized identifiers into `TicketInput`. The workflow must still scope every repository call to those identifiers; it never treats the model as an authorization authority.

### Expected collaborators

| Collaborator | Required behavior | Reference implementation | Typical integration |
|---|---|---|---|
| `CustomerDataRepository` | Return typed customer/account facts scoped to the supplied identity | SQLite deterministic scenarios | application database or customer-data API |
| `KnowledgeRepository` | Return versioned policy/guidance hits with provenance | trusted local FAISS semantic search | vector store, managed search, or knowledge service |
| `ModelGateway` | Return strict structured node outputs and usage | local/OpenAI `ChatOpenAI` integration | local llama.cpp for development; OpenAI endpoint for hosted execution |
| `CacheRepository` | TTL get/set/prune by namespace | SQLite TTL table | Redis or another shared cache |
| LangGraph checkpointer | Save graph super-step state by `thread_id` | `InMemorySaver` | durable LangGraph saver when resume is required |
| `AuditRepository` | Persist run summary and ordered append-only events | SQLite tables | operational database or event/audit service |
| `ActionGateway` | Execute only approved typed actions idempotently | mock action table | support platform, billing service, email service, or escalation queue |

### Shape A: independently deployed workflow service

```text
support UI / ticket system / upstream API
        │ authenticated and authorized request
        ▼
customer-support workflow service (FastAPI + LangGraph)
        ├── customer data service/database
        ├── knowledge/search service
        ├── model endpoint
        ├── cache/checkpoint/audit stores
        └── action or escalation service
```

The service boundary is the existing HTTP API. The client calls `POST /tickets/investigate` once. HTTP content negotiation selects only the response representation: JSON is the default, while `Accept: text/event-stream` streams fixed progress events followed by the final typed result. Both modes execute the same `SupportWorkflow.run` path and create one run. `GET /runs/{run_id}` and `/events` expose the persisted outcome and trace. The caller owns external ticket status changes and decides how to present the returned answer or escalation.

SSE improves customer feedback during model and retrieval latency; it is not background execution. The POST connection remains open until a final `result` or `error` event. Stable progress stages are `accepted`, `classifying`, `responding`, `declining`, `needs_information`, `planning`, `retrieving`, `drafting`, `reviewing`, `assessing_risk`, `finalizing`, and `completed`, depending on the selected route. Browsers should consume this POST response with streaming `fetch`; the native `EventSource` API cannot send the required POST body. A future queued architecture would instead create a run and expose a separate GET event stream, but that is intentionally not the contract of this synchronous workflow.

### Shape B: module inside a monolith

```python
workflow = SupportWorkflow(
    settings=settings,
    customer_data=application_customer_repository,
    knowledge=application_knowledge_repository,
    model=model_gateway,
    actions=application_action_gateway,
    audit=application_audit_repository,
)
result = await workflow.run(ticket_input)
```

The monolith may reuse its dependency injection, identity context, database pools, and transaction infrastructure. The workflow remains an application-service boundary: callers pass typed input and consume `FinalResult`; they do not invoke graph nodes directly or bypass the risk/action route.

### Integration sequence

1. The host authenticates the caller, authorizes the ticket/customer scope, and constructs `TicketInput`.
2. The workflow assigns `run_id`, snapshots its fixed controls, and invokes LangGraph with `thread_id=run_id`.
3. Graph nodes use the configured contracts to investigate and review the ticket.
4. Deterministic risk policy either permits the proposed action or converts it to escalation.
5. `ActionGateway` performs the typed idempotent action; reference actions are mocks.
6. The workflow returns `FinalResult` and persists ordered audit events.
7. The host updates its ticket, response channel, UI, or queue based on the returned outcome.

### Human escalation and action mapping

Human escalation is terminal for this graph, not a paused human-in-the-loop interrupt. When the workflow cannot reach a supported outcome, the integrated `ActionGateway` should register a support ticket, attach the conversation and investigation summaries, evidence references, unresolved questions, risk reasons, and `run_id`, and tell the customer that support will continue over email. The support team then owns any later refund, rejection, information request, or account action outside this workflow.

The checked-in gateway records this as a mock escalation. An application maps it to its existing ticketing and communication strategy. Ticket registration may call the ticketing system synchronously, or it may atomically persist/enqueue an idempotent delivery request and return after queue acceptance. That choice belongs to the host architecture and does not change the graph's terminal escalation semantics.

## 6. Module ownership

| Path | Owns | Must not own |
|---|---|---|
| `api/app.py` | HTTP lifecycle, validation, endpoints | business policy or SQL |
| `workflow/graph.py` | LangGraph nodes, edges, routing, orchestration budgets | vendor SDK objects |
| `workflow/state.py` | Typed per-run state | database connections |
| `domain/models.py` | Stable Pydantic domain and node outputs | ORM/vector models |
| `domain/contracts.py` | Repository/action/cache protocols | implementations |
| `services/evidence_fusion.py` | normalization, deduplication, reranking | retrieval SDK calls |
| `services/risk_policy.py` | deterministic minimum risk | prompt-only safety |
| `services/model_controls.py` | provider-neutral generation ceilings and text bounding | provider credentials |
| `services/prompts.py` | versioned node instructions and untrusted-data framing | provider credentials or side effects |
| `adapters/models.py` | local/OpenAI structured calls, validation repair, usage and response caching | risk decisions or actions |
| `adapters/sqlite.py` | reference schema, SQL translation, mock action idempotency, audit, cache storage | graph routing |
| `adapters/knowledge.py` | trusted Markdown loading, deterministic reference embeddings, FAISS indexing/search | action decisions |
| `adapters/cache.py` | provider-neutral cache decoration; reference stable keys and read-through behavior | policy decisions |
| `bootstrap.py` | validated provider selection and dependency wiring | workflow logic |

## 7. Control vectors

Control vectors are independent levers that constrain cost, latency, behavior, data volume, and side effects.

| Vector | Configuration/default | Enforcement point | Failure behavior |
|---|---:|---|---|
| Graph depth | `GRAPH_RECURSION_LIMIT=30` | LangGraph invocation | graph aborts rather than looping forever |
| Investigation iterations | `MAX_ITERATIONS=3` | workflow state/review loop boundary | escalate when exhausted |
| Tool calls | `MAX_TOOL_CALLS=8` | retrieval node | stop retrieval, fail closed if insufficient |
| Retrieved items | `MAX_RETRIEVED_ITEMS=30` | retrieval node | discard excess items |
| Draft evidence count | `MAX_RERANKED_ITEMS=8` | evidence fusion | only top bounded evidence proceeds |
| Evidence characters | `MAX_EVIDENCE_CHARACTERS=16000` | retrieval node | truncate/drop lower-ranked content |
| Ticket characters | `MAX_TICKET_CHARACTERS=10000` | workflow intake | reject oversized input |
| Response characters | `MAX_RESPONSE_CHARACTERS=6000` | finalize node | deterministic truncation |
| Model output | `MODEL_MAX_OUTPUT_TOKENS=1200` | `OpenAICompatibleModelGateway` | provider call uses the cap |
| Model calls | `MODEL_MAX_CALLS=10` | graph/model budget | no additional call; escalate |
| Model timeout | `MODEL_TIMEOUT_SECONDS=20` | chat-model client | fail safely after the bounded call |
| Repair attempts | `MODEL_MAX_REPAIR_ATTEMPTS=1` | structured-output adapter | reject invalid output after limit |
| Sampling | `MODEL_TEMPERATURE=0` | chat-model client | deterministic default |
| Cache freshness | `CACHE_TTL_SECONDS=300` | `CacheRepository`; SQLite in reference stack | expired entry is deleted and recomputed |
| Cache size | `CACHE_MAX_ENTRIES=1000` | prune after write | oldest entries evicted |
| Refund value | `MAX_ACTION_AMOUNT_MINOR=5000` | deterministic risk policy | high-value escalation |
| Action type | fixed allowlist | risk policy and typed action model | unknown action cannot execute |
| Identity/details | identifiers required for investigation | classification route | zero-tool `missing_information` response |
| Idempotency | ticket + normalized action hash | `ActionGateway`; mock adapter in reference stack | return prior action; no duplicate mutation |

`MODEL_MAX_OUTPUT_TOKENS` is deliberately named after the semantic control, not a particular SDK keyword. The model integration maps it to the LangChain chat-model limit and reports returned usage into `BudgetUsage`.

## 8. Caching architecture

### FAISS reference index and ingestion boundary

`scripts/seed_knowledge.py` loads the trusted Markdown documents under `data/knowledge`, splits them into bounded overlapping chunks, embeds them with `DeterministicSupportEmbeddings`, and persists a local FAISS index. `FaissKnowledgeRepository` loads only this locally created index and converts similarity results into provenance-bearing `EvidenceItem` objects. Because LangChain's FAISS metadata uses pickle-backed persistence, indexes from downloaded or otherwise untrusted sources must never be loaded with deserialization enabled.

The deterministic embeddings normalize common support concepts and produce reproducible vectors for reference tests; they are not prescribed for an integrated application. The application may provide its chosen embedding model and vector/search system while preserving `KnowledgeRepository` behavior and evidence metadata.

Asynchronous document ingestion is outside the ticket-execution workflow. A larger system can operate a separate ingestion service that parses, chunks, embeds, versions, validates, and publishes knowledge indexes. The support workflow only consumes the published searchable corpus. The synchronous seed command exists to create stable local data for development and evaluation.

The cache is an optimization, never an authority. Its behavior is defined at the contract/decorator boundary rather than by SQLite:

- `CacheRepository` is the stable contract.
- `SQLiteStore` is the reference `CacheRepository`, providing TTL-backed storage with a namespace/key primary key and expiry index.
- `CachedKnowledgeRepository` is a read-through decorator around any knowledge adapter.
- Knowledge cache keys hash normalized query inputs plus a schema version. Model-response keys include node, model, structured-output method, schema, prompt, temperature, and prompt version.
- Cached values contain complete `EvidenceItem` objects, including provenance; the cache does not manufacture evidence.
- Hits and misses are copied into `BudgetUsage` and therefore the final run record.
- Expired entries are removed on read; maximum-entry pruning occurs after writes.

Do not cache final action decisions or action execution. Customer/account facts are also uncached in the reference implementation because their freshness requirements differ from relatively stable policy documents. A shared cache adapter should use separate TTLs by namespace, protect sensitive values, support explicit invalidation when policy versions change, and satisfy the same `CacheRepository` behavior.

## 9. Model integration contract

`OpenAICompatibleModelGateway` uses LangChain's `ChatOpenAI` structured-output interface for both local OpenAI-compatible servers and OpenAI. Local and production execution share the same implementation; `MODEL_PROVIDER`, `MODEL_BASE_URL`, `MODEL_NAME`, and `MODEL_API_KEY` select the endpoint. Tests use `ScriptedModel` only as a test double.

Every model call:

1. Passes the output-token ceiling, timeout, temperature, and zero transport retries explicitly.
2. Validates directly into the target Pydantic schema.
3. Permits no more than the configured structured-output repair attempts.
4. Increments model-call and returned output-token usage.
5. Uses versioned, schema-aware response-cache keys when caching is enabled.
6. Records provider/model, usage, cache result, and failures in the audit stream.
7. Never lowers deterministic risk or directly invokes the action gateway.

## 10. Persistence, audit, and observability

There are three deliberately separate persistence concepts, each exposed through an orchestration or application boundary rather than tied conceptually to SQLite:

- **LangGraph checkpoint:** execution state for inspection/resume.
- **Run checkpoint:** the application-facing final/state snapshot in `workflow_runs`.
- **Audit event:** append-only business evidence about node/tool/risk/action behavior.

`GET /runs/{run_id}` returns the final snapshot and budgets. `GET /runs/{run_id}/events` returns ordered events. Repository queries record sanitized tool names, result counts, and evidence references rather than raw secrets. Operational metrics can derive run outcome, escalation rate, unsupported-claim rate, latency, iterations, tool/model calls, cache hit ratio, token consumption, and estimated cost.

### LangSmith traces

LangGraph and LangChain provide automatic LangSmith tracing when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are configured. `LANGSMITH_PROJECT` selects the trace project. Each graph invocation is named `customer-support-investigation` and carries `customer-support`/`workflow-v1` tags plus `run_id`, `ticket_id`, and model-provider metadata; those values propagate to nested graph and model runs. The `/health` response reports whether tracing is configured without exposing the API key.

LangSmith traces complement rather than replace `AuditRepository`: traces explain execution timing and nested model/graph behavior, while the application audit is the retained business record of evidence, risk, and action decisions. Tracing is off by default because inputs and outputs may contain customer data. An integrating application must configure LangSmith access, workspace, endpoint/region, retention, sampling, and anonymization according to its privacy policy before enabling it.

## 11. Running and verification

```powershell
python -m uv sync
python -m uv run --no-cache --no-sync python scripts/seed_data.py
python -m uv run --no-cache --no-sync python scripts/seed_knowledge.py
python -m uv run --no-cache --no-sync python scripts/run_demo.py
python -m uv run --no-cache --no-sync pytest -q --basetemp .pytest-tmp
python -m uv run --no-cache --no-sync uvicorn support_agent.api.app:app --reload
```

`--no-cache --no-sync` is useful on this Windows environment when the global uv cache is inaccessible; normal installations can use `uv run` after `uv sync`.

Application execution requires a configured model endpoint. `.env.example` shows a generic local OpenAI-compatible configuration. A live llama.cpp run was also verified against `http://127.0.0.1:8080/v1` using its reported model ID. Tests inject `ScriptedModel` and do not require a server.

The labeled corpus in `evals/cases.jsonl` currently contains 27 cases across conversational, out-of-scope, missing-information, billing, subscription, technical, account-security, escalation, action, risk, evidence, and forbidden-claim behavior. Run selected or bounded live cases with `scripts/run_evals.py`; expand stable case IDs as business scenarios are added.

## 12. Extension procedure

To add a provider, implement the relevant domain protocol, translate native values inside the adapter, register the explicit provider name in settings/bootstrap, and run contract/workflow tests. A database or vector adapter swap must not change LangGraph nodes. A model swap must not change the risk policy. An external action adapter must preserve idempotency and any approval requirements of the host system.

## 13. Workflow scope and current limitations

The agentic workflow now includes model-backed classification, planning, drafting and review; bounded reinvestigation; deterministic repository fixtures; provenance-preserving evidence; deterministic risk floors; allowlisted actions; idempotency; caching; and audit events.

The surrounding host application supplies ordinary software and platform concerns such as authentication, authorization, tenancy, public rate limiting, secrets, retention policy, deployment, and infrastructure operations. These are integration responsibilities rather than missing cognitive workflow stages.

Current workflow and integration limitations:

- Graph checkpoints are process-local, which is sufficient for the current non-paused flow; a durable saver is needed only if resumable approval or long-running recovery is introduced.
- Conversational, missing-information, and FAISS-backed duplicate-charge paths have been exercised against the local llama.cpp endpoint; broader live scenario evaluation remains useful.
- FAISS uses deterministic reference embeddings; integrated applications can supply their selected embedding and search implementation.
- The checked-in action gateway records mock outcomes; integrated applications map them to existing ticketing, email, escalation, refund, or CRM strategies.
- The labeled evaluation set contains 27 starter cases and should grow with business coverage.
- Docker files are present but still require runtime verification on a Docker-capable host.

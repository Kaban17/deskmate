# Deskmate Stage 2 (Intelligence) Design

Date: 2026-12-01

## Purpose

Stage 1 delivered the core platform: FastAPI, Postgres, Redis, Telegram bot, and
direct LLM chat. Stage 2 turns Deskmate into an actual internal helpdesk
assistant by adding three capabilities inside `ChatService`:

1. **Hybrid RAG on Qdrant**: Russian company knowledge base indexed with dense
   multilingual embeddings + sparse BM25-style vectors (RRF fusion), grounded
   answering with citations, and idempotent ingestion via CLI and `POST /admin/ingest`.
2. **Request Router**: classifies each incoming turn into `knowledge`, `action`,
   or `general` so simple questions stay fast and cached, policy questions hit
   RAG, and operational/personal requests go to the tool-calling agent.
3. **Tool-Calling Agent**: bounded multi-step loop over Postgres-backed helpdesk
   tickets, HR directory / vacation balance, and KB search, enforcing
   `users.role` (`employee` vs `admin`) and auditing every tool call.

Stage 2 is done when a user can ask company policy questions (answered from
`data/kb/` with citations), look up colleagues or their own vacation balance,
open and track helpdesk tickets, and run the entire stack with
`docker compose up`.

## Decisions agreed with the owner

- **Embeddings**: local `fastembed` (`intfloat/multilingual-e5-small`, 384-dim)
  hosted in a dedicated `embedder` Docker service (Python 3.14, OpenAI-compatible
  `POST /v1/embeddings`). This keeps `app` strictly on Python 3.15 (since
  `onnxruntime` has no `cp315` wheel), keeps the `app` image slim, and allows
  swapping to any OpenAI-compatible embedding API via `EMBEDDING_URL`.
- **Search**: hybrid search in Qdrant — dense cosine vectors + pure-Python
  sparse term-frequency vectors with Qdrant's server-side `Modifier.IDF`, fused
  via Reciprocal Rank Fusion (`Fusion.RRF`).
- **Agent tools**: helpdesk tickets in Postgres + HR directory & vacation
  balance + KB search tool. Uses `users.role` (`employee` / `admin`) introduced
  in Stage 1.
- **Ingestion**: Markdown corpus in `data/kb/`, indexed via both a CLI command
  (`deskmate-ingest`) and an authenticated `POST /admin/ingest` endpoint.
- **Interview notes**: every task still ends with a note in `docs/notes/NN-<topic>.md`
  explaining design choices and likely interview questions.

## Architecture

```mermaid
flowchart LR
    TG[Telegram] --> SVC[ChatService]
    API[POST /chat] --> SVC
    SVC --> RTR[RequestRouter]
    RTR -->|general| GEN[Direct LLM + Redis cache]
    RTR -->|knowledge| RAG[KnowledgeRetriever -> Grounded LLM]
    RTR -->|action| AGT[AgentLoop + ToolRegistry]
    RAG --> QD[(Qdrant: dense + sparse RRF)]
    RAG --> EMB[Embedder HTTP service]
    AGT --> QD
    AGT --> PG[(Postgres: tickets, employees, tool_calls)]
    SVC --> PG
    SVC --> RD[(Redis: context, general LLM cache)]
```

### Message flow in `ChatService`

1. Acquire per-user lock, save user message in Transaction 1, build context
   window (same as Stage 1).
2. If `router is None` (Stage 1 direct mode, used by existing Stage 1 unit tests),
   run the `general` path directly without an extra router call.
3. Otherwise call `RequestRouter.classify(window)` → `RouteDecision(route, query, reason)`:
   - `route` is `general` | `knowledge` | `action`.
   - `query` is an optional standalone Russian search query rewritten from the
     dialog window when `route == "knowledge"` (solving follow-ups like
     "А сколько дней?" with zero extra LLM calls; falls back to the latest user
     message if omitted).
   - If the router returns malformed JSON or an unknown label, log a warning and
     fall back to `knowledge` (read-only, safe).
   - If the LLM transport fails (`LLMError`), propagate as 502 / apology text.
4. Dispatch by route:
   - **`general`**: check Redis `LLMCache`; on miss call `llm.complete(system_prompt, window)`
     and cache the answer.
   - **`knowledge`**: skip `LLMCache` (KB can be updated at any time). Retrieve
     top-K chunks via hybrid search using `decision.query or text`; call
     `llm.complete(rag_prompt, window_with_context)`. `sources` is the
     deduplicated list of retrieved document titles (`list[str]`, deterministic —
     never regex-parsed from LLM prose). If Qdrant/Embedder raises
     `RetrievalError`, log a warning and save a Russian fallback apology as the
     assistant message (`model=None`, `route="knowledge"`, `sources=[]`) so
     `ChatResponse.message_id` stays valid.
   - **`action`**: skip `LLMCache` (tools have side effects and user-specific
     mutable state). Run `AgentLoop` with `ToolRegistry` bound to the current
     `User` (`id`, `role`). Each DB tool opens and commits its own short-lived
     session from `session_factory` — no DB transaction is ever held open across
     LLM HTTP calls.
5. Save assistant message (summing `input_tokens` and `output_tokens` across all
   LLM calls in the turn; `prompt_version` records `settings.prompt_version` for
   `general`, `"rag/v1"` for `knowledge`, `"agent/v1"` for `action`; plus
   `route`, `sources_json`, `latency_ms`) and any executed `tool_calls` in
   Transaction 2, refresh Redis context window, and return `ChatResult`.
   If `AgentLoop` raises mid-way after executing tools, any already-executed
   `tool_calls` are still persisted with `message_id=None` before re-raising.

### Fail-open behaviour

- **Redis**: unchanged from Stage 1 (fail-open).
- **Qdrant / Embedder**: on startup, `ensure_collection()` runs best-effort
  (fail-open). A missing or empty collection returns empty search results rather
  than `RetrievalError`. If Qdrant or the embedder is unreachable during a
  `knowledge` turn, log a warning and save/return a clean Russian fallback
  apology; inside an `action` turn, `search_knowledge_base` returns
  `ToolResult(is_error=True)`.
- **`GET /health`**: returns `{"status", "postgres", "redis", "qdrant"}`.
  Qdrant is probed via `await qdrant.get_collections()` (works identically for
  remote Qdrant and `AsyncQdrantClient(":memory:")`).
  - `200` with `status: "ok"` when all three are up.
  - `200` with `status: "degraded"` when Postgres is up but Redis or Qdrant is down.
  - `503` when Postgres is down.
- **Dependency injection in `create_app`**: `qdrant`, `embedder`, and `router`
  are optional keyword arguments alongside `llm`, `redis`, `engine`, `bot`,
  with `own_*` lifecycle cleanup in `lifespan`.

## LLM Client Extension

`src/deskmate/llm/base.py` keeps `complete(system, messages) -> LLMResponse`
unchanged and adds tool-calling support:

- `ToolDefinition(name, description, input_schema)`
- `ToolCall(id, name, arguments)`
- `ToolResult(tool_use_id, content, is_error=False)`
- `AgentTurn`: either `ChatMessage`, `AssistantToolCalls(text, tool_calls)`, or
  `ToolResults(results)`
- `LLMToolResponse(text, tool_calls, stop_reason, model, input_tokens, output_tokens)`
- `LLMClient.complete_with_tools(system, turns, tools, *, tool_choice=None) -> LLMToolResponse`

`ClaudeClient` maps these directly to Anthropic's `tools`, `tool_use`, and
`tool_result` content blocks with three Anthropic API invariants enforced:
1. Empty `text` is valid when `tool_calls` is non-empty (only raise `LLMError`
   when both `text.strip()` and `tool_calls` are empty).
2. When serializing `AssistantToolCalls`, omit empty text blocks (never send
   `{"type": "text", "text": ""}`).
3. Always serialize `tool_use.input` as a dict (`{}` for parameterless tools,
   never `None`).

`FakeLLMClient` accepts a scriptable queue of `LLMToolResponse`s (or a callable)
so router and agent tests are deterministic and never hit the network.

## Data Model Additions (Migration `0002_stage2_intelligence.py`)

| Table | Change / Columns | Notes |
|---|---|---|
| `messages` | + `route` (`String(16)`, nullable), + `sources_json` (`Text`, nullable) | Set on assistant messages. Check constraint: `route IN ('general', 'knowledge', 'action')`. |
| `tickets` | `id`, `user_id` (FK `users.id`), `category`, `title`, `description`, `status`, `priority`, `created_at`, `updated_at` | `category`: `it`, `hr`, `office`, `other`. `status`: `open`, `in_progress`, `resolved`, `closed` (default `open`). `priority`: `low`, `normal`, `high` (default `normal`). Index on `(user_id, created_at)`. |
| `employees` | `id`, `user_id` (nullable unique FK `users.id`), `full_name`, `email` (unique), `department`, `position`, `manager_name` (nullable), `vacation_days_left` (int, default 28), `office_location` | Seeded idempotently with realistic Russian company staff via `deskmate-seed`, plus demo users `api:demo` (linked to an employee row) and `api:admin` (`role='admin'`) so live smoke tests can exercise vacation balance and admin RBAC out of the box. |
| `tool_calls` | `id`, `dialog_id` (FK `dialogs.id`), `message_id` (nullable FK `messages.id`), `tool_name`, `arguments_json`, `result_json`, `is_error` (bool), `latency_ms` (int), `created_at` | Audit trail for every tool invocation in an agent turn (`message_id` is nullable so side-effecting tool calls are still audited if a later LLM step fails). Indexes on `dialog_id` and `message_id`. |

## Hybrid RAG Pipeline

### Knowledge Base (`data/kb/`)
Six Russian Markdown documents covering realistic internal helpdesk topics:
- `vacation-and-leave.md` (annual leave, sick leave, days off)
- `it-and-vpn.md` (VPN setup, password reset, hardware, IT SLA)
- `onboarding.md` (first day, badges, probation, access requests)
- `business-trips.md` (per diem, booking, expense reports)
- `security-policy.md` (2FA, data handling, reporting incidents)
- `office-and-benefits.md` (meeting rooms, health insurance, learning budget)

### Chunking & Idempotent Ingestion
- `chunk_markdown(source, text, max_chars=800, overlap=120)` splits by H2/H3
  headings first, keeping document title and section heading in metadata, then
  splits oversized sections by paragraph boundaries with overlap.
- Each chunk gets a deterministic UUID5 from `f"{source}:{chunk_index}"`.
- `ingest_directory(kb_dir, store, embedder)`:
  1. Fails fast if `kb_dir` does not exist or is unreadable (never wipes Qdrant on a bad path).
  2. Chunks and embeds all `*.md` files and upserts all current points **before** deleting stale IDs (crash-safe).
  3. Paginates `client.scroll(..., with_payload=False, with_vectors=False)` until `next_page_offset is None` and deletes stale canonical UUIDs not in the current set.
  4. Returns `IngestReport(files_processed, chunks_indexed, chunks_deleted)`.

### Embeddings & Sparse Vectors
- **Dense**: `Embedder` protocol → `HTTPEmbedder` calling `POST {EMBEDDING_URL}/v1/embeddings`
  with E5 prefixes (`"passage: "` for documents, `"query: "` for queries).
  Standalone `services/embedder/` runs `fastembed` (`intfloat/multilingual-e5-small`,
  384 dims) on Python 3.14.
- **Sparse**: `SparseEncoder` in pure Python — lowercase Unicode/Cyrillic
  tokenization, stopword filtering, deterministic `blake2b` hashing into
  positive 31-bit indices, term-frequency weights. Qdrant applies `Modifier.IDF`
  server-side. If a query yields empty sparse indices (e.g. punctuation or
  stopwords only), fall back to dense-only search.
- **Fusion**: `AsyncQdrantClient.query_points` with two `Prefetch` branches
  (`"dense"` and `"sparse"`, `limit = top_k * 3`) fused by `FusionQuery(fusion=Fusion.RRF)`.

## Tool-Calling Agent

### Tools & Access Control
| Tool | Role | Behaviour |
|---|---|---|
| `search_knowledge_base` | all | Hybrid RAG search over Qdrant; returns top chunks with source & section. |
| `create_ticket` | all | Creates a ticket in Postgres owned by `current_user.id`. `category` and `priority` validated via Pydantic `Literal[...]`. |
| `list_my_tickets` | all | Lists tickets owned by `current_user.id` (optional `status` filter validated via `Literal[...]`). |
| `get_ticket` | all / admin | Returns ticket details. Non-admins can only read their own tickets. |
| `update_ticket_status` | **admin only** | Updates ticket status (`Literal[...]`). Returns permission error (`is_error=True`) for `employee`. |
| `lookup_employee` | all | Searches `employees` by name/email/department (escaping `%`/`_` in `ILIKE`, `LIMIT 10`). Returns public directory fields only (never `vacation_days_left`). |
| `get_my_vacation_balance` | all | Returns `vacation_days_left` for the `employees` row linked to `current_user.id`. |

### Bounded Agent Loop
- Runs up to `AGENT_MAX_STEPS` (default `5`) iterations.
- Tool arguments are validated against Pydantic schemas before execution;
  validation errors and domain errors (e.g. ticket not found, permission denied)
  are returned as `ToolResult(is_error=True)` so the model can inform the user
  gracefully.
- Every DB tool opens and commits its own short-lived session from
  `session_factory`; no DB connection is held open across LLM HTTP calls.
- If the model still requests tools on the final step, the loop returns
  `ToolResult(is_error=True, content="Достигнут лимит шагов агента; сформулируй итоговый ответ на основе уже полученных данных.")`
  for every pending `tool_use` (preserving Anthropic's paired `tool_use`/`tool_result`
  requirement) and makes one final call with `tool_choice={"type": "none"}`.

## Prompts

Versioned under `prompts/`:
- `prompts/system/v2.md` — general assistant prompt (updated from v1; `Settings.prompt_version` keeps default `"v1"` for Stage 1 test compatibility while `.env.example` and `docker-compose.yml` set `PROMPT_VERSION=v2`).
- `prompts/router/v1.md` — strict JSON classifier returning `{"route": "general"|"knowledge"|"action", "query": "...", "reason": "..."}`.
- `prompts/rag/v1.md` — grounded QA prompt requiring inline citations (`[Название документа — Раздел]`) and forbidding hallucination when retrieved chunks do not answer the question. Telegram replies rely on these inline citations in `result.text`.
- `prompts/agent/v1.md` — helpdesk agent instructions (use tools for tickets/HR/KB, never invent ticket IDs or vacation balances, answer in Russian).

## REST API & CLI

- `POST /chat` response: `{"answer", "dialog_id", "message_id", "cached", "route", "sources"}`.
- `POST /admin/ingest`: authenticated via `X-API-Key` (checks `ADMIN_API_KEY` if
  set and non-blank, else `API_KEY`). Runs `ingest_directory` and returns
  `{"files_processed", "chunks_indexed", "chunks_deleted"}`.
- `GET /health`: `{"status", "postgres", "redis", "qdrant"}`.
- CLI entry points in `pyproject.toml` (`[project.scripts]`):
  - `deskmate-ingest`: runs KB ingestion against configured `QDRANT_URL` and `EMBEDDING_URL`.
  - `deskmate-seed`: idempotently seeds `employees` and demo `users` in Postgres.

## Configuration Additions

| Variable | Default | Notes |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Overridden to `http://qdrant:6333` in Compose |
| `QDRANT_COLLECTION` | `deskmate_kb` | |
| `EMBEDDING_URL` | `http://localhost:8001` | Overridden to `http://embedder:8001` in Compose |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | |
| `EMBEDDING_DIM` | `384` | |
| `KB_DIR` | `data/kb` | Set to `/app/data/kb` in image |
| `RAG_TOP_K` | `5` | |
| `AGENT_MAX_STEPS` | `5` | |
| `ADMIN_API_KEY` | none | Optional; blank/whitespace normalized to `None` (falls back to `API_KEY`) |

## Testing Strategy

- No test calls the real LLM, Telegram, or external embedding server.
- Postgres: real `PostgresContainer("postgres:17")` via `testcontainers`, running
  both `0001` and `0002` Alembic migrations.
- Qdrant: `AsyncQdrantClient(":memory:")` running real collection setup,
  dense + sparse (`Modifier.IDF`) indexing, and RRF hybrid search.
- Embeddings: deterministic `FakeEmbedder` in unit/integration tests; `HTTPEmbedder`
  tested against `httpx.MockTransport`.
- Router & Agent: tested via scriptable `FakeLLMClient` covering routing
  decisions, fallback on malformed JSON, multi-step tool chains, RBAC denial on
  `update_ticket_status`, privacy of `vacation_days_left`, and `max_steps` cap.

## Out of scope for Stage 2

MCP server, automated evals harness (RAGAS/LLM-as-a-judge), prompt-injection /
PII security test suite, OpenTelemetry tracing, CI/CD pipelines (all Stage 3).

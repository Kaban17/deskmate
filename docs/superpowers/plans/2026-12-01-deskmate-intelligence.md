# Deskmate Stage 2 (Intelligence) Implementation Plan

**Goal:** Add hybrid RAG on Qdrant (dense multilingual embeddings via an isolated `embedder` container + pure-Python sparse BM25 with Qdrant IDF/RRF), an LLM request router, and a bounded tool-calling agent over Postgres helpdesk tickets and an HR directory.

**Architecture:** `ChatService` delegates each turn to `RequestRouter` (`general` | `knowledge` | `action`). `general` uses direct LLM + Redis cache; `knowledge` runs hybrid Qdrant RAG with citations; `action` runs a bounded tool-calling `AgentLoop` with RBAC (`employee` vs `admin`) and Postgres audit logging. `app` stays on Python 3.15; `fastembed` runs in `services/embedder/` on Python 3.14.

**Spec:** `docs/superpowers/specs/2026-12-01-deskmate-intelligence-design.md`

## Global Constraints

- Python 3.15 in `app` (`qdrant-client` installs natively on `cp315`). `services/embedder/` uses Python 3.14 for `fastembed`/`onnxruntime`.
- All I/O is async. No sync DB, Redis, Qdrant, or HTTP calls in `app`.
- No test calls the real LLM, Telegram, or external embedding server.
- Redis and Qdrant are fail-open on chat requests; Postgres is required.
- User-facing bot text is Russian; code, comments, commit messages, and docs are English.
- Every task ends with a note at `docs/notes/NN-<topic>.md` (`## Why it is built this way` and `## What an interviewer might ask`) committed with the task.
- Commit messages carry no `Co-Authored-By` or attribution trailer.

## Review Focus

1. `general` turns still hit Redis `LLMCache`; `knowledge` and `action` turns never read or write `LLMCache`.
2. Re-running KB ingestion is idempotent and removes stale chunks when a file is modified or deleted.
3. Hybrid search combines dense + sparse (`Modifier.IDF`) via `Fusion.RRF` and returns citations.
4. `update_ticket_status` rejects `employee` users (`is_error=True`) and succeeds for `admin` users.
5. `lookup_employee` never leaks `vacation_days_left`; `get_my_vacation_balance` only reads the caller's own HR record.
6. `AgentLoop` terminates cleanly when `AGENT_MAX_STEPS` is reached.

## File Structure Additions

```
data/kb/
  vacation-and-leave.md  it-and-vpn.md  onboarding.md
  business-trips.md  security-policy.md  office-and-benefits.md
prompts/
  system/v2.md  router/v1.md  rag/v1.md  agent/v1.md
services/embedder/
  Dockerfile  pyproject.toml  app.py
alembic/versions/
  0002_stage2_intelligence.py
src/deskmate/
  cli.py                 deskmate-ingest, deskmate-seed
  db/seed.py             idempotent HR employee seed
  rag/
    embedder.py          Embedder protocol, HTTPEmbedder, FakeEmbedder, EmbeddingError
    sparse.py            SparseEncoder (pure-Python TF + blake2b hashing)
    chunker.py           chunk_markdown(), Chunk
    store.py             QdrantStore (hybrid RRF search, upsert, delete stale)
    ingest.py            ingest_directory(), IngestReport
    retriever.py         KnowledgeRetriever, RetrievedChunk
  router/
    classifier.py        Route, RouteDecision, RequestRouter
  agent/
    tools.py             ToolRegistry, 7 helpdesk/HR/KB tools with RBAC
    loop.py              AgentLoop, AgentResult, ExecutedToolCall
  api/
    admin.py             POST /admin/ingest
tests/
  test_llm_tools.py  test_stage2_repo.py  test_rag_components.py
  test_rag_store.py  test_router.py  test_agent.py  test_stage2_integration.py
docs/notes/
  09-llm-tools.md .. 16-stage2-docker.md
```

---

### Task 1: Dependencies, Stage 2 config, and LLM tool-calling interface

**Files:**
- Modify: `pyproject.toml`, `.env.example`, `src/deskmate/config.py`, `src/deskmate/prompts.py`, `src/deskmate/llm/base.py`, `src/deskmate/llm/claude.py`, `src/deskmate/llm/fake.py`
- Create: `tests/test_llm_tools.py`, `docs/notes/09-llm-tools.md`

**Steps:**
- [ ] Add `qdrant-client` and `httpx` to runtime dependencies (`uv add qdrant-client httpx`).
- [ ] Extend `Settings` with `qdrant_url`, `qdrant_collection`, `embedding_url`, `embedding_model`, `embedding_dim`, `kb_dir`, `rag_top_k`, `agent_max_steps`, `admin_api_key` (normalize blank `admin_api_key` to `None`; keep `prompt_version` default `"v1"` for Stage 1 test compatibility, set `PROMPT_VERSION=v2` in `.env.example`).
- [ ] Generalize `load_prompt(version, category="system")` so it loads `prompts/<category>/<version>.md` (keeping `load_prompt("v1")` backward-compatible).
- [ ] Write failing tests in `tests/test_llm_tools.py` covering `ClaudeClient.complete_with_tools` (text + `tool_use` + `tool_result` mapping, empty text allowed when `tool_calls` present, no empty text blocks emitted, `{}` input for parameterless tools, `tool_choice`, `APIError` wrapping) and scriptable `FakeLLMClient.complete_with_tools`.
- [ ] Implement `ToolDefinition`, `ToolCall`, `ToolResult`, `AssistantToolCalls`, `ToolResults`, `LLMToolResponse`, and `complete_with_tools` on `LLMClient`, `ClaudeClient`, and `FakeLLMClient`.
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/09-llm-tools.md` and commit as `feat: extend config and LLM client with tool calling`.

---

### Task 2: Database schema (tickets, employees, tool_calls) and HR seed

**Files:**
- Modify: `src/deskmate/db/models.py`, `src/deskmate/db/repo.py`, `tests/conftest.py`
- Create: `alembic/versions/0002_stage2_intelligence.py`, `src/deskmate/db/seed.py`, `tests/test_stage2_repo.py`, `docs/notes/10-stage2-database.md`

**Steps:**
- [ ] Write failing tests in `tests/test_stage2_repo.py`: ticket CRUD + status updates + ownership filtering, HR employee lookup (`ILIKE` by name/email/department) + vacation balance by `user_id`, tool call audit logging, message `route` & `sources_json` storage, and idempotent `seed_employees`.
- [ ] Add `Ticket`, `Employee`, `ToolCallRecord` (`message_id` nullable) models and `Message.route` / `Message.sources_json` columns in `models.py`, including FK indexes (`tickets(user_id, created_at)`, `tool_calls(dialog_id)`, `tool_calls(message_id)`).
- [ ] Create Alembic migration `0002_stage2_intelligence.py`. Update `conftest.py` truncation fixture to include `tool_calls`, `tickets`, `employees`.
- [ ] Implement repository functions in `repo.py` (escaping `%`/`_` and applying `LIMIT 10` in employee lookup) and idempotent `seed_employees` in `db/seed.py` (including demo `api:demo` linked employee and `api:admin` admin user).
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/10-stage2-database.md` and commit as `feat: add tickets, employees, tool_calls tables and HR seed`.

---

### Task 3: Knowledge base corpus, chunker, embedder client, and sparse encoder

**Files:**
- Create: `data/kb/vacation-and-leave.md`, `data/kb/it-and-vpn.md`, `data/kb/onboarding.md`, `data/kb/business-trips.md`, `data/kb/security-policy.md`, `data/kb/office-and-benefits.md`, `src/deskmate/rag/__init__.py`, `src/deskmate/rag/chunker.py`, `src/deskmate/rag/embedder.py`, `src/deskmate/rag/sparse.py`, `tests/test_rag_components.py`, `docs/notes/11-rag-embeddings.md`

**Steps:**
- [ ] Write the 6 Russian internal policy documents in `data/kb/`.
- [ ] Write failing tests in `tests/test_rag_components.py` covering Markdown heading-aware chunking + overlap + deterministic chunk IDs, `HTTPEmbedder` (with `httpx.MockTransport`, E5 `"passage: "`/`"query: "` prefixes, error wrapping), `FakeEmbedder`, and `SparseEncoder` (Cyrillic tokenization, stopwords, deterministic positive indices + TF weights).
- [ ] Implement `chunker.py`, `embedder.py`, `sparse.py`.
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/11-rag-embeddings.md` and commit as `feat: add KB corpus, markdown chunker, embedder client and sparse encoder`.

---

### Task 4: Qdrant hybrid store, idempotent ingestor, and retriever

**Files:**
- Create: `src/deskmate/rag/store.py`, `src/deskmate/rag/ingest.py`, `src/deskmate/rag/retriever.py`, `tests/test_rag_store.py`, `docs/notes/12-qdrant-hybrid-rag.md`

**Steps:**
- [ ] Write failing tests in `tests/test_rag_store.py` against `AsyncQdrantClient(":memory:")` + `FakeEmbedder`:
  - Collection creation with `"dense"` (Cosine) + `"sparse"` (`Modifier.IDF`).
  - Hybrid RRF search returns relevant chunks with metadata, handles exact Russian keyword queries, and falls back to dense-only when sparse indices are empty.
  - Missing/empty collection returns empty results instead of raising `RetrievalError`.
  - Re-ingesting the same directory is idempotent (0 stale chunks deleted, no duplicates) and fails fast if `kb_dir` is missing.
  - Deleting or shrinking a file upserts new chunks first and removes stale chunks via paginated `scroll`.
  - `KnowledgeRetriever.search` wraps Qdrant/Embedder errors cleanly in `RetrievalError`.
- [ ] Implement `QdrantStore`, `ingest_directory`, and `KnowledgeRetriever`.
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/12-qdrant-hybrid-rag.md` and commit as `feat: add Qdrant hybrid RRF store, ingestor and retriever`.

---

### Task 5: Request router and Stage 2 prompts

**Files:**
- Create: `prompts/system/v2.md`, `prompts/router/v1.md`, `prompts/rag/v1.md`, `prompts/agent/v1.md`, `src/deskmate/router/__init__.py`, `src/deskmate/router/classifier.py`, `tests/test_router.py`, `docs/notes/13-router.md`

**Steps:**
- [ ] Write versioned Russian prompts (`system/v2.md`, `router/v1.md` with optional `query` rewrite, `rag/v1.md`, `agent/v1.md`).
- [ ] Write failing tests in `tests/test_router.py`: parses valid JSON routes (`general`, `knowledge`, `action`) and optional `query`, strips Markdown code fences if the LLM wraps JSON, falls back to `knowledge` on malformed JSON or unknown route, propagates `LLMError`.
- [ ] Implement `RequestRouter`.
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/13-router.md` and commit as `feat: add request router and Stage 2 prompts`.

---

### Task 6: Tool-calling agent loop and helpdesk/HR/KB tools

**Files:**
- Create: `src/deskmate/agent/__init__.py`, `src/deskmate/agent/tools.py`, `src/deskmate/agent/loop.py`, `tests/test_agent.py`, `docs/notes/14-agent-tools.md`

**Steps:**
- [ ] Write failing tests in `tests/test_agent.py`:
  - Multi-step tool execution (e.g. `search_knowledge_base` → `create_ticket` → final Russian answer) with audit records.
  - RBAC: `employee` cannot call `update_ticket_status` (`is_error=True`) or read another user's ticket via `get_ticket`; `admin` can.
  - Privacy: `lookup_employee` returns public fields only (no `vacation_days_left`); `get_my_vacation_balance` returns caller's balance or clear unlinked message.
  - Invalid tool arguments / unknown tool name return `ToolResult(is_error=True)` instead of crashing.
  - `AGENT_MAX_STEPS` cap forces a clean final response without infinite loops.
- [ ] Implement `ToolRegistry` (7 tools with Pydantic `Literal` arg validation and short-lived `session_factory` sessions per tool call) and `AgentLoop` (paired `tool_result` + `tool_choice={"type": "none"}` on `max_steps`).
- [ ] Run `uv run pytest -v && uv run ruff check .`.
- [ ] Write `docs/notes/14-agent-tools.md` and commit as `feat: add tool-calling agent loop and helpdesk/HR/KB tools`.

---

### Task 7: Wire router, RAG, and agent into `ChatService`, API, health, and CLI

**Files:**
- Modify: `src/deskmate/chat/service.py`, `src/deskmate/api/chat.py`, `src/deskmate/api/deps.py`, `src/deskmate/api/health.py`, `src/deskmate/main.py`, `pyproject.toml`
- Create: `src/deskmate/api/admin.py`, `src/deskmate/cli.py`, `tests/test_stage2_integration.py`, `docs/notes/15-orchestration-and-api.md`

**Steps:**
- [ ] Write failing integration tests in `tests/test_stage2_integration.py` (and update existing Stage 1 tests where response shape gained `route`/`sources` and `/health` gained `qdrant`):
  - `general` route hits Redis `LLMCache`; `knowledge` and `action` bypass `LLMCache`.
  - `knowledge` route retrieves from Qdrant, passes grounded prompt, returns citations in `sources`, and persists `route` + `sources_json` in Postgres.
  - `knowledge` route degrades gracefully when Qdrant/Embedder raises `RetrievalError`.
  - `action` route runs `AgentLoop`, persists `tool_calls` rows in Postgres linked to the assistant message.
  - `POST /admin/ingest` enforces API key and returns `IngestReport`.
  - `GET /health` reports `qdrant: true/false` (`degraded` when Qdrant is down, `503` when Postgres is down).
- [ ] Wire `QdrantStore`, `HTTPEmbedder`, `KnowledgeRetriever`, `RequestRouter`, `AgentLoop` into `ChatService` (optional kwargs defaulting to `None` so Stage 1 unit/bot tests stay untouched) and `main.py` lifespan (injectable `qdrant`, `embedder`, `router` with `own_*` cleanup; `await qdrant.get_collections()` for `/health`).
- [ ] Add `POST /admin/ingest` and `[project.scripts]` CLI entry points `deskmate-ingest` / `deskmate-seed` in `pyproject.toml`.
- [ ] Run `uv run pytest -v && uv run ruff check . && uv run ruff format --check .`.
- [ ] Write `docs/notes/15-orchestration-and-api.md` and commit as `feat: integrate router, hybrid RAG and agent into ChatService and API`.

---

### Task 8: Embedder microservice, Docker Compose stack, README, and live smoke test

**Files:**
- Create: `services/embedder/Dockerfile`, `services/embedder/pyproject.toml`, `services/embedder/app.py`, `docs/notes/16-stage2-docker.md`
- Modify: `Dockerfile`, `docker-compose.yml`, `README.md`

**Steps:**
- [ ] Build `services/embedder/` (Python 3.14 + FastAPI + `fastembed` with `intfloat/multilingual-e5-small`, `POST /v1/embeddings` + `GET /health`).
- [ ] Update `Dockerfile` to copy `data/kb/` and set `KB_DIR=/app/data/kb`.
- [ ] Update `docker-compose.yml` to add `qdrant` (`qdrant/qdrant:v1.13.4` with TCP bash healthcheck `:> /dev/tcp/127.0.0.1/6333`) and `embedder` (cache volume, `start_period: 120s`, `app` depends on `qdrant`/`embedder` with `condition: service_started` since `app` is fail-open) plus `PROMPT_VERSION=v2` and `alembic upgrade head && deskmate-seed && uvicorn ...`.
- [ ] Start stack (`docker compose up --build -d`), verify all 5 services are `healthy`, run `POST /admin/ingest`, and live smoke-test all 3 routes (`general`, `knowledge` with vacation policy citation, `action` creating a ticket and listing it).
- [ ] Update `README.md` with Stage 2 architecture, endpoints, CLI commands, and notes links.
- [ ] Run `uv run pytest -v && uv run ruff check . && uv run ruff format --check .`.
- [ ] Write `docs/notes/16-stage2-docker.md` and commit as `feat: add embedder service, Qdrant Compose stack and Stage 2 README`.

# Stage 2 Orchestration, Admin Ingest, Health, and CLI

## Why it is built this way

- **Single `ChatService` orchestrator for both REST and Telegram**: routing (`general` / `knowledge` / `action`), hybrid RAG retrieval, tool-calling execution, audit logging, and caching all live inside `ChatService` so Telegram and HTTP stay thin adapters with identical behavior.
- **Selective `LLMCache` usage**: only `general` turns read from and write to Redis `LLMCache`. `knowledge` answers can change whenever `POST /admin/ingest` refreshes policies, and `action` answers depend on live per-user DB state (tickets, vacation balance), so caching them would serve stale or cross-user data.
- **Fail-open health checks for Redis and Qdrant**: `GET /health` returns HTTP 503 only when Postgres is down (the system of record). When Redis or Qdrant is unreachable, `/health` returns HTTP 200 with `"status": "degraded"` so the app remains usable for the routes that do not depend on the degraded dependency.
- **Separate admin key with safe fallback**: `POST /admin/ingest` checks `ADMIN_API_KEY` when configured, falling back to `API_KEY` when unset so local development works with minimal config while production deployments can isolate operational endpoints.
- **Entry-point CLIs (`deskmate-ingest`, `deskmate-seed`)**: registered in `[project.scripts]` so Docker startup (`alembic upgrade head && deskmate-seed && uvicorn ...`) and operators can invoke idempotent seeding and KB re-indexing directly without `python -m` paths.

## What an interviewer might ask

1. **Why bypass `LLMCache` for `knowledge` and `action` routes?**
   `knowledge` answers depend on the current KB index (a policy update would stay stale until cache TTL expires), and `action` answers depend on mutable user-specific state (ticket IDs, vacation days) and side effects (creating a ticket must actually create a ticket, not replay a cached reply).

2. **How do you prevent losing tool audit records if the LLM fails mid-agent-loop?**
   `AgentLoop` wraps mid-loop `LLMError` in `AgentLLMError` carrying `executed_tools`. `ChatService` catches it, persists those rows to `tool_calls` with `message_id = NULL` in a short transaction, and re-raises so the API still returns 502 while the side effect remains auditable.

3. **Why does `/health` return 200 `degraded` instead of 503 when Qdrant is down?**
   Because Postgres is the only hard dependency required to store dialogs, run general chat, and execute Postgres-backed helpdesk/HR tools. Returning 503 would make an orchestrator pull the pod out of rotation even though most capabilities still work.

# Deskmate

Deskmate is an AI helpdesk assistant for internal company services. Employees
ask questions in Telegram or through a REST API, and Deskmate answers in
Russian using Claude (or an Anthropic-compatible gateway). It classifies each
request into a `general`, `knowledge` (hybrid RAG on Qdrant), or `action`
(bounded tool-calling agent over Postgres helpdesk tickets and HR directory)
route.

## Roadmap

1. **Core** (done): FastAPI, Postgres, Redis, LLM chat and Telegram bot via `docker compose up`.
2. **Intelligence** (this stage): hybrid dense+sparse RAG on Qdrant, LLM request router, and a bounded tool-calling agent over helpdesk tickets and HR data.
3. **Differentiators** (next): MCP server, evals, security tests and CI.

## Architecture (stage 2)

```mermaid
flowchart LR
    TG[Telegram] -->|webhook or polling| BOT[aiogram handlers]
    CLIENT[HTTP client] -->|POST /chat, X-API-Key| API[FastAPI routes]
    ADMIN[Operator] -->|POST /admin/ingest| API
    BOT --> SVC[ChatService]
    API --> SVC
    SVC --> RT[RequestRouter]
    RT -->|general| CACHE[(Redis: context + LLM cache)]
    RT -->|knowledge| RET[KnowledgeRetriever]
    RT -->|action| AG[AgentLoop + ToolRegistry]
    RET --> EMB[Embedder service: fastembed]
    RET --> QD[(Qdrant: dense + sparse IDF, RRF)]
    AG --> RET
    AG --> PG[(Postgres: users, dialogs, messages, tickets, employees, tool_calls)]
    SVC --> PG
    SVC --> LLM[LLMClient]
    LLM --> CL[Claude / Anthropic-compatible API]
```

The bot runs inside the FastAPI process. Handlers are thin; all logic lives in
`ChatService`, which `POST /chat` shares. Redis and Qdrant are fail-open: if
Redis is down, context is rebuilt from Postgres; if Qdrant is down, `/health`
reports `degraded` and non-RAG routes keep working. Messages from one user are
serialised by an in-process lock, so the app runs as a single process.

## Quick start

Requires Docker with Compose.

```bash
cp .env.example .env
# edit .env: set ANTHROPIC_API_KEY (and optional ANTHROPIC_BASE_URL) and API_KEY
docker compose up --build -d
docker compose ps        # postgres, redis, qdrant, embedder, app become healthy

# 1. Check health
curl -s localhost:8000/health

# 2. Index the Russian knowledge base (data/kb/*.md) into Qdrant
curl -s -X POST localhost:8000/admin/ingest \
  -H 'X-API-Key: <your API_KEY or ADMIN_API_KEY>'

# 3. Try all three routes
# general:
curl -s -X POST localhost:8000/chat \
  -H 'X-API-Key: <your API_KEY>' -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","text":"Привет! Кто ты?"}'

# knowledge (hybrid RAG with citations):
curl -s -X POST localhost:8000/chat \
  -H 'X-API-Key: <your API_KEY>' -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","text":"Сколько дней отпуска положено и за сколько дней подавать заявление?"}'

# action (tool-calling agent over seeded HR profile & helpdesk tickets):
curl -s -X POST localhost:8000/chat \
  -H 'X-API-Key: <your API_KEY>' -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","text":"Сколько у меня осталось дней отпуска?"}'
```

`docker compose` runs Alembic migrations, seeds the demo HR directory
(`deskmate-seed`, creating `api:demo` as employee and `api:admin` as admin),
and starts uvicorn. Only port 8000 is published. Data lives in named volumes
`pgdata`, `qdrant_data`, and `embedder_cache`.

### CLI commands

Inside the `app` container (or local `uv run`):

- `deskmate-seed` — idempotently seed the HR directory and demo users (`api:demo`, `api:admin`).
- `deskmate-ingest` — idempotently chunk, embed, and index `KB_DIR` (`data/kb/*.md`) into Qdrant, removing stale chunks.

### Telegram

Create a bot with @BotFather and put the token in `.env`.

- Local development: `BOT_MODE=polling` and `TELEGRAM_BOT_TOKEN=...`. No public URL needed.
- Production: `BOT_MODE=webhook`, `TELEGRAM_BOT_TOKEN`, `WEBHOOK_BASE_URL` (public HTTPS) and `WEBHOOK_SECRET`.

Restart with `docker compose up -d` after editing `.env`.

## API

- `POST /chat`: header `X-API-Key`, body `{"user_id": str, "text": str}`. Returns `{"answer", "dialog_id", "message_id", "cached", "route", "sources"}`. 401 for a bad key, 422 for invalid input, 502 `{"detail": "LLM unavailable"}` when the LLM call fails (user message and any executed tool audit rows stay saved).
- `POST /admin/ingest`: header `X-API-Key` (`ADMIN_API_KEY` if set, otherwise `API_KEY`). Indexes `KB_DIR` into Qdrant and returns `{"files_processed", "chunks_indexed", "chunks_deleted"}`.
- `GET /health`: `{"status", "postgres", "redis", "qdrant"}`. `ok`, `degraded` (Redis or Qdrant down) or 503 (Postgres down).

## Configuration

Set in `.env` (see `.env.example`).

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://deskmate:deskmate@localhost:5432/deskmate` | Overridden by Compose |
| `REDIS_URL` | `redis://localhost:6379/0` | Overridden by Compose |
| `QDRANT_URL` | `http://localhost:6333` | Overridden by Compose |
| `QDRANT_COLLECTION` | `deskmate_kb` | Qdrant hybrid collection name |
| `EMBEDDING_URL` | `http://localhost:8001` | Overridden by Compose (`services/embedder`) |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384-dim multilingual model |
| `EMBEDDING_DIM` | `384` | Must match `EMBEDDING_MODEL` |
| `KB_DIR` | `data/kb` | Set to `/app/data/kb` in the image |
| `RAG_TOP_K` | `5` | Chunks returned by hybrid search |
| `AGENT_MAX_STEPS` | `5` | Max tool-calling iterations per turn |
| `ANTHROPIC_API_KEY` | none | Required unless an LLM client is injected |
| `ANTHROPIC_BASE_URL` | none | Optional Anthropic-compatible proxy URL |
| `LLM_MODEL` | `claude-sonnet-5-5` | |
| `LLM_MAX_TOKENS` | `1024` | |
| `PROMPT_VERSION` | `v1` (`v2` in Compose / `.env.example`) | Selects `prompts/system/<version>.md` |
| `API_KEY` | none | Required; a blank value is rejected at startup |
| `ADMIN_API_KEY` | none | Optional separate key for `/admin/*` (falls back to `API_KEY`) |
| `BOT_MODE` | `off` | `off`, `polling` or `webhook` |
| `TELEGRAM_BOT_TOKEN` | none | Required unless `BOT_MODE=off` |
| `WEBHOOK_BASE_URL`, `WEBHOOK_SECRET` | none | Required when `BOT_MODE=webhook` |
| `CONTEXT_WINDOW` | `20` | Messages sent to the LLM |
| `CONTEXT_TTL_S`, `CACHE_TTL_S`, `DEDUPE_TTL_S` | `3600` | Redis TTLs in seconds |
| `DIALOG_IDLE_MINUTES` | `30` | Idle time before a dialog closes |
| `PROMPTS_DIR` | repo `prompts/` | Set to `/app/prompts` in the image |

## Development

Python 3.15 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -v
uv run ruff check . && uv run ruff format --check .
```

Tests never call the real LLM, embedder, or Telegram. Postgres tests start a
real instance with testcontainers (Docker must be running); Redis is faked with
`fakeredis`; Qdrant runs in-memory via `AsyncQdrantClient(":memory:")`.

## Design decisions

Each stage has a note with the reasoning and likely interview questions.

1. [Scaffold](docs/notes/01-scaffold.md)
2. [Database](docs/notes/02-database.md)
3. [LLM client](docs/notes/03-llm.md)
4. [Redis](docs/notes/04-redis.md)
5. [Chat service](docs/notes/05-chat-service.md)
6. [REST API](docs/notes/06-api.md)
7. [Telegram bot](docs/notes/07-telegram.md)
8. [Docker](docs/notes/08-docker.md)
9. [LLM tool calling](docs/notes/09-llm-tools.md)
10. [Stage 2 database & HR seed](docs/notes/10-stage2-database.md)
11. [KB chunking, embeddings & sparse encoding](docs/notes/11-rag-embeddings.md)
12. [Qdrant hybrid RAG & ingestion](docs/notes/12-qdrant-hybrid-rag.md)
13. [Request router & prompts](docs/notes/13-router.md)
14. [Agent loop & RBAC tools](docs/notes/14-agent-tools.md)
15. [Orchestration, admin API & CLI](docs/notes/15-orchestration-and-api.md)
16. [Stage 2 Docker & embedder service](docs/notes/16-stage2-docker.md)

# Stage 2 Docker Stack and Embedder Microservice

## Why it is built this way

- **Dedicated Python 3.14 `embedder` microservice**: `onnxruntime` (required by `fastembed`) ships prebuilt wheels for Python 3.14 but not Python 3.15. Isolating embeddings into `services/embedder/` keeps the main `app` on Python 3.15, avoids bloating the `app` image with ONNX Runtime, and exposes a standard OpenAI-compatible `POST /v1/embeddings` contract (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384-dim).
- **Named volumes for model cache and Qdrant storage**: mounting `embedder_cache:/cache/fastembed` and `qdrant_data:/qdrant/storage` prevents re-downloading the 220 MB ONNX model or losing the vector index across container restarts.
- **Fail-open startup dependencies**: `app` waits for `postgres` and `redis` with `condition: service_healthy`, but only `condition: service_started` for `qdrant` and `embedder`. While the embedding model downloads on first boot (`start_period: 120s`), `app` is already up and serving `general` and Postgres-backed `action` routes, reporting `status: degraded` on `/health` until Qdrant is ready.
- **Minimal TCP healthcheck for Qdrant**: `qdrant/qdrant:v1.13.4` does not include `curl` or `wget`, so Compose uses bash's built-in `: > /dev/tcp/127.0.0.1/6333` check.
- **Startup migration + idempotent seed**: `app` runs `alembic upgrade head && deskmate-seed && exec uvicorn ...` so fresh environments always have the schema and demo HR directory (`api:demo`, `api:admin`) ready immediately.

## What an interviewer might ask

1. **Why run embeddings in a separate container instead of in-process inside FastAPI?**
   Three reasons: (a) runtime isolation — `onnxruntime` can track Python 3.14 while the web app runs on Python 3.15; (b) resource isolation — CPU-heavy ONNX inference doesn't compete with the asyncio web workers and can be scaled or replaced with a hosted OpenAI-compatible API via one env var (`EMBEDDING_URL`); (c) faster `app` rebuilds during development.

2. **Why doesn't `app` wait for `embedder` to be `healthy` before starting?**
   On a cold start, downloading the embedding model can take 30–60 seconds. Blocking `app` on `embedder` would make the entire helpdesk API unavailable even for routes that don't touch embeddings (general chat, ticket CRUD, vacation balance).

3. **How did you pick the local embedding model?**
   `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` is natively supported in `fastembed`, handles Russian and English queries well, produces compact 384-dim vectors, and weighs ~220 MB — small enough for fast cold starts and local CPU inference, while hybrid sparse BM25/IDF + RRF covers exact Russian/English identifiers (`WireGuard`, `2-НДФЛ`, `SLA`).

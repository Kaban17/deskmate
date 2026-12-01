# Qdrant Hybrid Search and Idempotent Ingestion

## Why it is built this way

- **RRF hybrid fusion in Qdrant**: `QdrantStore.hybrid_search` runs two `Prefetch` branches (`"dense"` cosine + `"sparse"` with server-side `Modifier.IDF`) and merges them with `FusionQuery(fusion=Fusion.RRF)`. Reciprocal Rank Fusion is rank-based, so it avoids brittle manual weighting between cosine scores (`[0, 1]`) and unbounded BM25/IDF scores.
- **Dense-only fallback for empty sparse vectors**: if a user sends punctuation or stopwords only, `SparseEncoder` returns empty indices; `hybrid_search` automatically falls back to dense-only `query_points` instead of failing.
- **Crash-safe idempotent ingestion**: `ingest_directory` fails fast if `kb_dir` is missing (never wiping Qdrant on a misconfigured path), upserts all current deterministic UUID5 chunks *before* deleting stale IDs, and paginates `scroll` until `next_page_offset is None`.
- **In-memory Qdrant in tests**: `AsyncQdrantClient(":memory:")` executes the same collection setup, `Modifier.IDF` sparse scoring, and `Fusion.RRF` logic as the real server in milliseconds without adding another Docker container to the unit test suite.

## What an interviewer might ask

1. **Why use Reciprocal Rank Fusion (RRF) instead of a weighted sum of dense and sparse scores?**
   Cosine similarity and BM25/IDF scores live on incompatible scales that vary per query. RRF combines `1 / (k + rank)` across lists, making it scale-invariant and robust out of the box without per-corpus tuning.

2. **How do you keep a vector index in sync when Markdown docs are edited or deleted?**
   Deterministic UUID5 IDs (`source:chunk_index`) overwrite modified chunks in place; after upserting all current chunks, we diff against all stored IDs (via paginated `scroll`) and delete only the stale ones. Upserting before deleting ensures a crash mid-ingest never leaves the KB empty.

3. **What happens if a query arrives before `POST /admin/ingest` has ever run?**
   `hybrid_search` checks `collection_exists` and returns `[]` cleanly instead of raising a 404 error, so the RAG prompt can tell the user the knowledge base has no matching information rather than returning a 500.

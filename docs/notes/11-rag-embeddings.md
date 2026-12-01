# Knowledge Base Chunking, Embeddings and Sparse Encoding

## Why it is built this way

- **Heading-aware Markdown chunking**: splitting on `##`/`###` headings first preserves semantic boundaries and attaches document `title` and `section` metadata to every chunk, so citations read naturally (`[Отпуска, больничные и отгулы — Как оформить отпуск]`). Oversized sections fall back to paragraph splitting with character overlap.
- **Deterministic UUID5 chunk IDs**: deriving each point ID from `f"{source}:{chunk_index}"` makes re-ingestion idempotent — unchanged chunks overwrite cleanly in place instead of creating duplicates.
- **Isolated HTTP embedding service (`HTTPEmbedder`)**: keeping `fastembed`/`onnxruntime` in a separate Python 3.14 container keeps `app` on Python 3.15, shrinks the `app` image, and speaks the standard OpenAI `/v1/embeddings` contract so the provider can be swapped with one env var. When an E5-family model is configured, `HTTPEmbedder` automatically applies `"passage: "` and `"query: "` prefixes centrally.
- **Pure-Python sparse encoder + Qdrant `Modifier.IDF`**: instead of pulling another ML runtime for BM25, `SparseEncoder` computes Cyrillic-aware term-frequency vectors hashed via `blake2b` into positive 31-bit indices, and Qdrant applies IDF weighting server-side.

## What an interviewer might ask

1. **Why use heading-aware chunking instead of fixed-size character splitting?**
   Fixed windows cut across policy sections and lose the heading that gives context (e.g. a paragraph saying "за 14 дней" means nothing without knowing whether it refers to vacation or international business trips). Preserving H1/H2 metadata keeps chunks self-contained and enables readable citations.

2. **Why add `"passage: "` and `"query: "` prefixes in `HTTPEmbedder`?**
   The `intfloat/multilingual-e5-*` family was trained asymmetrically with those exact instruction prefixes; omitting them measurably degrades retrieval quality.

3. **Why combine dense embeddings with sparse BM25 vectors?**
   Dense vectors capture paraphrases and semantics ("как уйти в отпуск" ↔ "заявление на ежегодный отпуск"), while sparse vectors catch exact identifiers, acronyms, and numbers (`WireGuard`, `2-НДФЛ`, `WPA2-Enterprise`, `302`). RRF fusion gets the best of both without tuning fragile score weights.

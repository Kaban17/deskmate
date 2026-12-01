from dataclasses import dataclass
from pathlib import Path

from deskmate.rag.chunker import Chunk, chunk_markdown
from deskmate.rag.embedder import Embedder
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore


@dataclass(frozen=True)
class IngestReport:
    files_processed: int
    chunks_indexed: int
    chunks_deleted: int


async def ingest_directory(
    kb_dir: Path | str,
    store: QdrantStore,
    embedder: Embedder,
    *,
    sparse_encoder: SparseEncoder | None = None,
    batch_size: int = 32,
    allow_empty: bool = False,
) -> IngestReport:
    """Idempotently index all Markdown files in `kb_dir` into Qdrant.

    Fails fast if `kb_dir` does not exist or has no `.md` files (unless `allow_empty=True`);
    upserts current chunks before deleting stale IDs.
    """
    root = Path(kb_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {root}")

    encoder = sparse_encoder or SparseEncoder()
    files = sorted(root.glob("*.md"))
    if not files and not allow_empty:
        raise ValueError(f"No Markdown files found in knowledge base directory: {root}")
    all_chunks: list[Chunk] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(path.name, text))

    await store.ensure_collection()

    # Upsert all current chunks first so an error mid-run never leaves the KB empty.
    for start in range(0, len(all_chunks), batch_size):
        batch = all_chunks[start : start + batch_size]
        texts = [f"{c.title}\n{c.section}\n{c.content}" for c in batch]
        dense = await embedder.embed_documents(texts)
        sparse = [encoder.encode(t) for t in texts]
        await store.upsert_chunks(batch, dense, sparse)

    current_ids = {c.id for c in all_chunks}
    existing_ids = await store.list_all_ids()
    stale_ids = sorted(existing_ids - current_ids)
    await store.delete_ids(stale_ids)

    return IngestReport(
        files_processed=len(files),
        chunks_indexed=len(all_chunks),
        chunks_deleted=len(stale_ids),
    )

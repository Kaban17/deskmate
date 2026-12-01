from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import AsyncQdrantClient

from deskmate.rag.embedder import FakeEmbedder
from deskmate.rag.ingest import ingest_directory
from deskmate.rag.retriever import KnowledgeRetriever, RetrievalError
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore


async def test_hybrid_search_returns_relevant_chunks_and_dense_fallback():
    client = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(client, "test_kb", vector_size=embedder.dimension)
    retriever = KnowledgeRetriever(store, embedder, SparseEncoder())

    kb_dir = Path(__file__).parent.parent / "data" / "kb"
    report = await ingest_directory(kb_dir, store, embedder)
    assert report.files_processed == 6
    assert report.chunks_indexed >= 15
    assert report.chunks_deleted == 0

    vpn_hits = await retriever.search("WireGuard VPN подключение", top_k=3)
    assert vpn_hits
    assert any("it-and-vpn.md" in h.source for h in vpn_hits)

    vac_hits = await retriever.search("Сколько дней отпуска положено?", top_k=3)
    assert vac_hits
    assert any("vacation-and-leave.md" in h.source for h in vac_hits)

    # Stopwords/punctuation only -> empty sparse vector -> falls back to dense-only without error.
    fallback_hits = await retriever.search("... ! ?", top_k=2)
    assert len(fallback_hits) == 2

    await client.close()


async def test_missing_collection_returns_empty_results():
    client = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(client, "nonexistent_kb", vector_size=embedder.dimension)
    retriever = KnowledgeRetriever(store, embedder, SparseEncoder())

    assert await retriever.search("отпуск", top_k=3) == []
    await client.close()


async def test_ingest_is_idempotent_and_removes_stale_chunks(tmp_path):
    client = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(client, "test_kb", vector_size=embedder.dimension)

    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    f1.write_text("# Doc A\n\n## Sec 1\n\nПервый раздел.\n\n## Sec 2\n\nВторой раздел.\n")
    f2.write_text("# Doc B\n\n## Sec 1\n\nТретий раздел.\n")

    r1 = await ingest_directory(tmp_path, store, embedder)
    assert (r1.files_processed, r1.chunks_indexed, r1.chunks_deleted) == (2, 3, 0)

    # Second run with unchanged files is idempotent.
    r2 = await ingest_directory(tmp_path, store, embedder)
    assert (r2.files_processed, r2.chunks_indexed, r2.chunks_deleted) == (2, 3, 0)

    # Delete b.md and shrink a.md to 1 section -> 2 stale chunks must be deleted.
    f2.unlink()
    f1.write_text("# Doc A\n\n## Sec 1\n\nОбновлённый первый раздел.\n")
    r3 = await ingest_directory(tmp_path, store, embedder)
    assert (r3.files_processed, r3.chunks_indexed, r3.chunks_deleted) == (1, 1, 2)

    all_ids = await store.list_all_ids(page_size=1)
    assert len(all_ids) == 1
    await client.close()


async def test_ingest_fails_fast_on_missing_directory(tmp_path):
    client = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(client, "test_kb", vector_size=embedder.dimension)

    with pytest.raises(FileNotFoundError):
        await ingest_directory(tmp_path / "missing", store, embedder)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No Markdown files"):
        await ingest_directory(empty_dir, store, embedder)
    await client.close()


async def test_retriever_wraps_embedder_and_qdrant_errors():
    client = AsyncQdrantClient(":memory:")
    store = QdrantStore(client, "test_kb", vector_size=32)
    failing_embedder = FakeEmbedder(dimension=32, fail=True)
    retriever = KnowledgeRetriever(store, failing_embedder, SparseEncoder())

    with pytest.raises(RetrievalError):
        await retriever.search("отпуск")

    broken_qdrant = MagicMock()
    broken_qdrant.collection_exists = AsyncMock(side_effect=RuntimeError("qdrant down"))
    broken_store = QdrantStore(broken_qdrant, "test_kb", vector_size=32)
    retriever2 = KnowledgeRetriever(broken_store, FakeEmbedder(dimension=32), SparseEncoder())
    with pytest.raises(RetrievalError):
        await retriever2.search("отпуск")

    await client.close()

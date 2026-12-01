import asyncio

from qdrant_client import AsyncQdrantClient

from deskmate.config import Settings
from deskmate.db.seed import seed_employees
from deskmate.db.session import make_engine, make_session_factory
from deskmate.rag.embedder import HTTPEmbedder
from deskmate.rag.ingest import ingest_directory
from deskmate.rag.store import QdrantStore


async def _run_ingest() -> None:
    cfg = Settings()
    qdrant = AsyncQdrantClient(url=cfg.qdrant_url, check_compatibility=False)
    embedder = HTTPEmbedder(cfg.embedding_url, cfg.embedding_model, cfg.embedding_dim)
    store = QdrantStore(qdrant, cfg.qdrant_collection, cfg.embedding_dim)
    try:
        report = await ingest_directory(cfg.kb_dir, store, embedder)
        print(
            f"Indexed {report.chunks_indexed} chunks from {report.files_processed} files "
            f"(deleted {report.chunks_deleted} stale)."
        )
    finally:
        await embedder.aclose()
        await qdrant.close()


async def _run_seed() -> None:
    cfg = Settings()
    engine = make_engine(cfg.database_url)
    session_factory = make_session_factory(engine)
    try:
        async with session_factory() as session:
            inserted = await seed_employees(session)
            await session.commit()
        print(f"Seeded {inserted} employees.")
    finally:
        await engine.dispose()


def ingest_main() -> None:
    asyncio.run(_run_ingest())


def seed_main() -> None:
    asyncio.run(_run_seed())

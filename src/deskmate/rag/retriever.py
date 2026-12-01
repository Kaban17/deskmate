from dataclasses import dataclass

from deskmate.rag.embedder import Embedder, EmbeddingError
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore


class RetrievalError(Exception):
    """Raised when embedding or Qdrant search fails."""


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    title: str
    section: str
    content: str
    score: float


class KnowledgeRetriever:
    """Embeds a query (dense + sparse) and runs hybrid RRF search in Qdrant."""

    def __init__(
        self,
        store: QdrantStore,
        embedder: Embedder,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._sparse = sparse_encoder or SparseEncoder()

    async def search(self, query: str, *, top_k: int = 5) -> list[RetrievedChunk]:
        try:
            dense = await self._embedder.embed_query(query)
            sparse = self._sparse.encode(query)
            hits = await self._store.hybrid_search(dense, sparse, limit=top_k)
        except EmbeddingError as exc:
            raise RetrievalError(str(exc)) from exc
        except Exception as exc:
            raise RetrievalError(f"Qdrant search failed: {exc}") from exc
        return [
            RetrievedChunk(
                source=h.source,
                title=h.title,
                section=h.section,
                content=h.content,
                score=h.score,
            )
            for h in hits
        ]

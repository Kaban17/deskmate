from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models

from deskmate.rag.chunker import Chunk
from deskmate.rag.sparse import SparseVectorData


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    source: str
    title: str
    section: str
    content: str


class QdrantStore:
    """Async Qdrant collection wrapper supporting dense + sparse (IDF) hybrid RRF search."""

    def __init__(self, client: AsyncQdrantClient, collection: str, vector_size: int) -> None:
        self._client = client
        self._collection = collection
        self._vector_size = vector_size

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    async def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
    ) -> None:
        if not chunks:
            return
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={
                    "dense": dense,
                    "sparse": models.SparseVector(
                        indices=sparse.indices,
                        values=sparse.values,
                    ),
                },
                payload={
                    "source": chunk.source,
                    "title": chunk.title,
                    "section": chunk.section,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                },
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        await self._client.upsert(collection_name=self._collection, points=points)

    async def list_all_ids(self, *, page_size: int = 256) -> set[str]:
        if not await self._client.collection_exists(self._collection):
            return set()
        ids: set[str] = set()
        offset = None
        while True:
            records, next_offset = await self._client.scroll(
                collection_name=self._collection,
                limit=page_size,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for rec in records:
                ids.add(str(rec.id))
            if next_offset is None:
                break
            offset = next_offset
        return ids

    async def delete_ids(self, ids: list[str]) -> None:
        if not ids:
            return
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.PointIdsList(points=ids),
        )

    async def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        *,
        limit: int = 5,
    ) -> list[SearchHit]:
        if not await self._client.collection_exists(self._collection):
            return []

        if sparse_vector.indices:
            prefetch_limit = max(limit * 3, 15)
            response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_vector,
                        using="dense",
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values,
                        ),
                        using="sparse",
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=dense_vector,
                using="dense",
                limit=limit,
                with_payload=True,
            )

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    id=str(point.id),
                    score=float(point.score),
                    source=str(payload.get("source", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    content=str(payload.get("content", "")),
                )
            )
        return hits

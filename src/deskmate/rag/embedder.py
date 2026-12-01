import hashlib
import math
import re
from typing import Protocol

import httpx


class EmbeddingError(Exception):
    """Raised when the embedding service fails or returns an invalid payload."""


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class HTTPEmbedder:
    """Calls an OpenAI-compatible POST /v1/embeddings service (e.g. services/embedder)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        *,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dimension = dimension
        self._own_client = client is None
        self._client = client or httpx.AsyncClient(base_url=self._base_url, timeout=timeout_s)

    @property
    def dimension(self) -> int:
        return self._dimension

    async def aclose(self) -> None:
        if self._own_client:
            await self._client.aclose()

    async def _request(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        try:
            response = await self._client.post(
                "/v1/embeddings",
                json={"model": self._model, "input": inputs},
            )
            response.raise_for_status()
            payload = response.json()
            items = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [list(map(float, item["embedding"])) for item in items]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc
        if len(vectors) != len(inputs):
            raise EmbeddingError(f"Expected {len(inputs)} embeddings, got {len(vectors)}")
        for vec in vectors:
            if len(vec) != self._dimension:
                raise EmbeddingError(
                    f"Expected embedding dimension {self._dimension}, got {len(vec)}"
                )
        return vectors

    async def health_check(self) -> bool:
        try:
            response = await self._client.get("/health")
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if "e5" in self._model.lower():
            texts = [f"passage: {t}" for t in texts]
        return await self._request(texts)

    async def embed_query(self, text: str) -> list[float]:
        query = f"query: {text}" if "e5" in self._model.lower() else text
        vectors = await self._request([query])
        return vectors[0]


_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")


class FakeEmbedder:
    """Deterministic unit-vector embedder for tests (zero network / ONNX deps)."""

    def __init__(self, dimension: int = 32, *, fail: bool = False) -> None:
        self._dimension = dimension
        self.fail = fail

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        if self.fail:
            raise EmbeddingError("fake embedder failure")
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower()) or [text.lower() or "empty"]
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    async def health_check(self) -> bool:
        return not self.fail

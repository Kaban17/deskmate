import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding
from pydantic import BaseModel

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH", "/cache/fastembed")


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    os.makedirs(CACHE_DIR, exist_ok=True)
    app.state.model = await asyncio.to_thread(
        TextEmbedding, model_name=MODEL_NAME, cache_dir=CACHE_DIR
    )
    yield


app = FastAPI(title="Deskmate Embedder", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/v1/embeddings")
async def create_embeddings(body: EmbeddingRequest) -> dict[str, object]:
    texts = [body.input] if isinstance(body.input, str) else list(body.input)
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")
    model: TextEmbedding = app.state.model
    vectors = await asyncio.to_thread(lambda: [v.tolist() for v in model.embed(texts)])
    return {
        "object": "list",
        "model": MODEL_NAME,
        "data": [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in enumerate(vectors)
        ],
    }

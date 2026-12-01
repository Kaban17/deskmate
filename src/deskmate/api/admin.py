import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from deskmate.api.deps import require_admin_api_key
from deskmate.rag.ingest import ingest_directory

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


class IngestResponse(BaseModel):
    files_processed: int
    chunks_indexed: int
    chunks_deleted: int


@router.post(
    "/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_admin_api_key)],
)
async def ingest(request: Request) -> IngestResponse:
    lock: asyncio.Lock = request.app.state.ingest_lock
    if lock.locked():
        raise HTTPException(status_code=409, detail="KB ingestion already in progress")

    settings = request.app.state.settings
    store = request.app.state.qdrant_store
    embedder = request.app.state.embedder
    async with lock:
        try:
            report = await ingest_directory(settings.kb_dir, store, embedder)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception:
            logger.warning("KB ingestion failed", exc_info=True)
            raise HTTPException(status_code=502, detail="KB ingestion failed") from None
    return IngestResponse(
        files_processed=report.files_processed,
        chunks_indexed=report.chunks_indexed,
        chunks_deleted=report.chunks_deleted,
    )

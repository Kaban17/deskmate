import asyncio
import logging

from fastapi import APIRouter, Request, Response
from sqlalchemy import text

router = APIRouter()
logger = logging.getLogger(__name__)

CHECK_TIMEOUT_S = 2.0


async def _postgres_ok(engine) -> bool:
    async def probe() -> None:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    try:
        await asyncio.wait_for(probe(), CHECK_TIMEOUT_S)
    except Exception:
        logger.warning("postgres health check failed", exc_info=True)
        return False
    return True


async def _redis_ok(redis) -> bool:
    try:
        await asyncio.wait_for(redis.ping(), CHECK_TIMEOUT_S)
    except Exception:
        logger.warning("redis health check failed", exc_info=True)
        return False
    return True


async def _qdrant_ok(qdrant) -> bool:
    if qdrant is None:
        return False
    try:
        await asyncio.wait_for(qdrant.get_collections(), CHECK_TIMEOUT_S)
    except Exception:
        logger.warning("qdrant health check failed", exc_info=True)
        return False
    return True


async def _embedder_ok(embedder) -> bool:
    if embedder is None or not hasattr(embedder, "health_check"):
        return False
    try:
        return bool(await asyncio.wait_for(embedder.health_check(), CHECK_TIMEOUT_S))
    except Exception:
        logger.warning("embedder health check failed", exc_info=True)
        return False


@router.get("/health")
async def health(request: Request, response: Response) -> dict:
    postgres, redis, qdrant, embedder = await asyncio.gather(
        _postgres_ok(request.app.state.engine),
        _redis_ok(request.app.state.redis),
        _qdrant_ok(getattr(request.app.state, "qdrant", None)),
        _embedder_ok(getattr(request.app.state, "embedder", None)),
    )
    if not postgres:
        response.status_code = 503
    return {
        "status": "ok" if postgres and redis and qdrant and embedder else "degraded",
        "postgres": postgres,
        "redis": redis,
        "qdrant": qdrant,
        "embedder": embedder,
    }

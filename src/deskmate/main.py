import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from aiogram import Bot
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine

from deskmate.agent.loop import AgentLoop
from deskmate.agent.tools import ToolRegistry
from deskmate.api import admin, chat, health
from deskmate.bot.setup import build_bot, build_dispatcher, start_bot, stop_bot, webhook_router
from deskmate.cache.context import ContextStore
from deskmate.cache.dedupe import UpdateDeduper
from deskmate.cache.llm_cache import LLMCache
from deskmate.chat.service import ChatService
from deskmate.config import Settings, get_settings
from deskmate.db.session import make_engine, make_session_factory
from deskmate.llm.base import LLMClient
from deskmate.llm.claude import ClaudeClient
from deskmate.rag.embedder import Embedder, HTTPEmbedder
from deskmate.rag.retriever import KnowledgeRetriever
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore
from deskmate.router.classifier import RequestRouter


def build_redis(url: str) -> Redis:
    # The cache stores use the client's return values as str, so responses must be decoded.
    return Redis.from_url(url, decode_responses=True)


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    redis: Redis | None = None,
    engine: AsyncEngine | None = None,
    bot: Bot | None = None,
    qdrant: AsyncQdrantClient | None = None,
    embedder: Embedder | None = None,
    router: RequestRouter | None = None,
    enable_routing: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        if llm is None and not cfg.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required when no LLM client is injected")

        # Only resources created here are disposed here; injected ones belong to the caller.
        own_engine = engine is None
        own_redis = redis is None
        own_qdrant = qdrant is None
        own_embedder = embedder is None
        own_llm = llm is None

        db_engine = engine if engine is not None else make_engine(cfg.database_url)
        redis_client = redis if redis is not None else build_redis(cfg.redis_url)
        qdrant_client = (
            qdrant
            if qdrant is not None
            else AsyncQdrantClient(url=cfg.qdrant_url, check_compatibility=False)
        )
        embedder_client: Embedder = (
            embedder
            if embedder is not None
            else HTTPEmbedder(cfg.embedding_url, cfg.embedding_model, cfg.embedding_dim)
        )
        llm_client: LLMClient | None = None

        try:
            llm_client = (
                llm
                if llm is not None
                else ClaudeClient(cfg.anthropic_api_key, cfg.llm_model, cfg.llm_max_tokens)
            )
            session_factory = make_session_factory(db_engine)
            qdrant_store = QdrantStore(
                qdrant_client, cfg.qdrant_collection, embedder_client.dimension
            )
            retriever = KnowledgeRetriever(qdrant_store, embedder_client, SparseEncoder())

            req_router: RequestRouter | None = None
            agent_loop: AgentLoop | None = None
            if enable_routing:
                req_router = router if router is not None else RequestRouter(llm_client)
                registry = ToolRegistry(session_factory, retriever, rag_top_k=cfg.rag_top_k)
                agent_loop = AgentLoop(llm_client, registry, max_steps=cfg.agent_max_steps)

            app.state.settings = cfg
            app.state.engine = db_engine
            app.state.redis = redis_client
            app.state.qdrant = qdrant_client
            app.state.qdrant_store = qdrant_store
            app.state.embedder = embedder_client
            app.state.ingest_lock = asyncio.Lock()
            app.state.chat_service = ChatService(
                session_factory,
                llm_client,
                ContextStore(redis_client, cfg.context_window, cfg.context_ttl_s),
                LLMCache(redis_client, cfg.cache_ttl_s),
                cfg,
                router=req_router,
                retriever=retriever if enable_routing else None,
                agent=agent_loop,
            )
            bot_started = False
            if cfg.bot_mode != "off":
                service = app.state.chat_service
                if bot is None:
                    app.state.bot, app.state.dp = build_bot(cfg, service)
                    app.state.bot_owned = True
                else:
                    app.state.bot, app.state.dp = bot, build_dispatcher(service)
                    app.state.bot_owned = False
                if cfg.bot_mode == "webhook":
                    deduper = UpdateDeduper(redis_client, cfg.dedupe_ttl_s)
                    app.state.webhook_tasks = set()
                    app.include_router(
                        webhook_router(
                            app.state.bot,
                            app.state.dp,
                            deduper,
                            cfg.webhook_secret or "",
                            app.state.webhook_tasks,
                        )
                    )
                try:
                    await start_bot(app, cfg)
                except BaseException:
                    await stop_bot(app)
                    raise
                bot_started = True
            try:
                yield
            finally:
                if bot_started:
                    await stop_bot(app)
        finally:
            if own_llm and isinstance(llm_client, ClaudeClient):
                await llm_client.aclose()
            if own_embedder and isinstance(embedder_client, HTTPEmbedder):
                await embedder_client.aclose()
            if own_qdrant:
                await qdrant_client.close()
            if own_redis:
                await redis_client.aclose()
            if own_engine:
                await db_engine.dispose()

    app = FastAPI(title="Deskmate", lifespan=lifespan)
    app.include_router(chat.router)
    app.include_router(admin.router)
    app.include_router(health.router)
    return app

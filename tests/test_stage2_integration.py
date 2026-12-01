import json
from unittest.mock import AsyncMock, MagicMock

import httpx
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select

from deskmate.agent.loop import AgentLoop
from deskmate.agent.tools import ToolRegistry
from deskmate.cache.context import ContextStore
from deskmate.cache.llm_cache import LLMCache
from deskmate.chat.service import ChatService
from deskmate.config import Settings
from deskmate.db.models import Message, ToolCallRecord
from deskmate.db.seed import seed_employees
from deskmate.llm.base import LLMResponse, LLMToolResponse, ToolCall
from deskmate.llm.fake import FakeLLMClient
from deskmate.main import create_app
from deskmate.rag.embedder import FakeEmbedder
from deskmate.rag.ingest import ingest_directory
from deskmate.rag.retriever import KnowledgeRetriever
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore
from deskmate.router.classifier import RequestRouter

H = {"X-API-Key": "test-key"}


async def _client(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


class _SequenceLLM(FakeLLMClient):
    """FakeLLMClient that pops `complete()` replies from a queue."""

    def __init__(self, replies: list[str], tool_responses: list[LLMToolResponse] | None = None):
        super().__init__(tool_responses=tool_responses)
        self._replies = list(replies)

    async def complete(self, system, messages):
        self.calls.append((system, list(messages)))
        if self.fail:
            return await super().complete(system, messages)
        text = self._replies.pop(0) if self._replies else self.reply
        return LLMResponse(text=text, model="fake", input_tokens=5, output_tokens=3)


async def test_general_route_uses_llm_cache_and_knowledge_bypasses_it(
    session_factory, settings, redis, tmp_path
):
    (tmp_path / "vac.md").write_text("# Отпуска\n\n## Длительность\n\n28 календарных дней.\n")
    qdrant = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(qdrant, "kb", vector_size=32)
    await ingest_directory(tmp_path, store, embedder)
    retriever = KnowledgeRetriever(store, embedder, SparseEncoder())

    llm = _SequenceLLM(
        [
            # Turn 1: general (miss)
            '{"route": "general", "query": null, "reason": "greeting"}',
            "Привет! Чем помочь?",
            # Turn 2: same general message from another user -> cache hit (only router called!)
            '{"route": "general", "query": null, "reason": "greeting"}',
            # Turn 3: knowledge
            '{"route": "knowledge", "query": "сколько дней отпуска", "reason": "policy"}',
            "Положено 28 календарных дней [Отпуска — Длительность].",
            # Turn 4: identical knowledge message -> must NOT hit LLMCache
            '{"route": "knowledge", "query": "сколько дней отпуска", "reason": "policy"}',
            "Положено 28 календарных дней [Отпуска — Длительность].",
        ]
    )

    service = ChatService(
        session_factory,
        llm,
        ContextStore(redis, settings.context_window, settings.context_ttl_s),
        LLMCache(redis, settings.cache_ttl_s),
        settings,
        router=RequestRouter(llm),
        retriever=retriever,
        agent=AgentLoop(llm, ToolRegistry(session_factory, retriever)),
    )

    r1 = await service.handle_message("api:u1", "Привет")
    assert r1.route == "general" and r1.cached is False and r1.sources == ()

    r2 = await service.handle_message("api:u2", "Привет")
    assert r2.route == "general" and r2.cached is True and r2.text == "Привет! Чем помочь?"

    r3 = await service.handle_message("api:u3", "Сколько дней отпуска?")
    assert r3.route == "knowledge" and r3.cached is False and r3.sources == ("Отпуска",)

    r4 = await service.handle_message("api:u4", "Сколько дней отпуска?")
    assert r4.route == "knowledge" and r4.cached is False

    # Verify Postgres persisted route and sources_json on the assistant message.
    async with session_factory() as s:
        msg = await s.get(Message, r3.message_id)
        assert msg is not None
        assert msg.route == "knowledge"
        assert json.loads(msg.sources_json or "[]") == ["Отпуска"]

    await qdrant.close()


async def test_knowledge_route_degrades_gracefully_when_retrieval_fails(
    session_factory, settings, redis
):
    qdrant = AsyncQdrantClient(":memory:")
    store = QdrantStore(qdrant, "kb", vector_size=32)
    retriever = KnowledgeRetriever(store, FakeEmbedder(dimension=32, fail=True), SparseEncoder())

    llm = _SequenceLLM(
        [
            '{"route": "knowledge", "query": "VPN", "reason": "policy"}',
            "К сожалению, база знаний временно недоступна.",
        ]
    )
    service = ChatService(
        session_factory,
        llm,
        ContextStore(redis, settings.context_window, settings.context_ttl_s),
        LLMCache(redis, settings.cache_ttl_s),
        settings,
        router=RequestRouter(llm),
        retriever=retriever,
    )
    res = await service.handle_message("api:alice", "Как настроить VPN?")
    assert res.route == "knowledge"
    assert res.sources == ()
    assert "недоступна" in res.text
    await qdrant.close()


async def test_action_route_executes_agent_and_audits_tool_calls(session_factory, settings, redis):
    async with session_factory() as s:
        await seed_employees(s)
        await s.commit()

    llm = _SequenceLLM(
        replies=['{"route": "action", "query": null, "reason": "vacation"}'],
        tool_responses=[
            LLMToolResponse(
                text="",
                tool_calls=[ToolCall("t1", "get_my_vacation_balance", {})],
                stop_reason="tool_use",
                model="fake",
                input_tokens=10,
                output_tokens=4,
            ),
            LLMToolResponse(
                text="У вас осталось 18 календарных дней отпуска.",
                tool_calls=[],
                stop_reason="end_turn",
                model="fake",
                input_tokens=12,
                output_tokens=8,
            ),
        ],
    )
    service = ChatService(
        session_factory,
        llm,
        ContextStore(redis, settings.context_window, settings.context_ttl_s),
        LLMCache(redis, settings.cache_ttl_s),
        settings,
        router=RequestRouter(llm),
        agent=AgentLoop(llm, ToolRegistry(session_factory)),
    )

    res = await service.handle_message("api:demo", "Сколько у меня осталось дней отпуска?")
    assert res.route == "action" and res.cached is False
    assert "18" in res.text

    async with session_factory() as s:
        rows = (await s.scalars(select(ToolCallRecord))).all()
        assert len(rows) == 1
        assert rows[0].tool_name == "get_my_vacation_balance"
        assert rows[0].message_id == res.message_id
        assert rows[0].is_error is False


async def test_admin_ingest_and_health_endpoints(clean_env, redis, engine, tmp_path):
    (tmp_path / "doc.md").write_text("# Тест\n\n## Раздел\n\nТекст документа.\n")
    cfg = Settings(
        api_key="user-key",
        admin_api_key="admin-secret",
        kb_dir=str(tmp_path),
        embedding_dim=32,
        bot_mode="off",
        _env_file=None,
    )
    qdrant = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    llm = _SequenceLLM(['{"route": "general", "query": null, "reason": "hi"}', "Привет!"])

    app = create_app(
        cfg,
        llm=llm,
        redis=redis,
        engine=engine,
        qdrant=qdrant,
        embedder=embedder,
    )
    async for c in _client(app):
        # Health reports qdrant and embedder: True
        h = await c.get("/health")
        assert h.status_code == 200
        assert h.json() == {
            "status": "ok",
            "postgres": True,
            "redis": True,
            "qdrant": True,
            "embedder": True,
        }

        # Admin endpoint rejects user key and missing key
        assert (await c.post("/admin/ingest")).status_code == 401
        assert (await c.post("/admin/ingest", headers={"X-API-Key": "user-key"})).status_code == 401

        # Admin endpoint accepts admin_api_key
        ing = await c.post("/admin/ingest", headers={"X-API-Key": "admin-secret"})
        assert ing.status_code == 200
        assert ing.json() == {"files_processed": 1, "chunks_indexed": 1, "chunks_deleted": 0}

        # Concurrent ingest returns 409 Conflict
        async with app.state.ingest_lock:
            conflict = await c.post("/admin/ingest", headers={"X-API-Key": "admin-secret"})
            assert conflict.status_code == 409

        # /chat returns route and sources
        chat = await c.post(
            "/chat",
            json={"user_id": "alice", "text": "Привет"},
            headers={"X-API-Key": "user-key"},
        )
        assert chat.status_code == 200
        body = chat.json()
        assert body["route"] == "general" and body["sources"] == []

    await qdrant.close()


async def test_health_degraded_when_qdrant_or_embedder_down(settings, fake_llm, redis, engine):
    broken_qdrant = MagicMock()
    broken_qdrant.get_collections = AsyncMock(side_effect=RuntimeError("qdrant down"))
    app = create_app(
        settings,
        llm=fake_llm,
        redis=redis,
        engine=engine,
        qdrant=broken_qdrant,
        embedder=FakeEmbedder(dimension=32, fail=True),
        enable_routing=False,
    )
    async for c in _client(app):
        h = await c.get("/health")
        assert h.status_code == 200
        assert h.json() == {
            "status": "degraded",
            "postgres": True,
            "redis": True,
            "qdrant": False,
            "embedder": False,
        }

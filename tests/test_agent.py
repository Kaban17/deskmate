import json

import pytest
from qdrant_client import AsyncQdrantClient

from deskmate.agent.loop import _STEP_LIMIT_NOTE, AgentLLMError, AgentLoop
from deskmate.agent.tools import ToolContext, ToolRegistry
from deskmate.db import repo
from deskmate.db.seed import seed_employees
from deskmate.llm.base import ChatMessage, LLMToolResponse, ToolCall
from deskmate.llm.claude import _serialize_turn
from deskmate.llm.fake import FakeLLMClient
from deskmate.rag.embedder import FakeEmbedder
from deskmate.rag.ingest import ingest_directory
from deskmate.rag.retriever import KnowledgeRetriever
from deskmate.rag.sparse import SparseEncoder
from deskmate.rag.store import QdrantStore


async def test_agent_multi_step_kb_and_ticket_creation(session_factory, tmp_path):
    (tmp_path / "vpn.md").write_text("# IT\n\n## VPN\n\nИспользуется WireGuard VPN.\n")
    qdrant = AsyncQdrantClient(":memory:")
    embedder = FakeEmbedder(dimension=32)
    store = QdrantStore(qdrant, "kb", vector_size=32)
    await ingest_directory(tmp_path, store, embedder)
    retriever = KnowledgeRetriever(store, embedder, SparseEncoder())

    async with session_factory() as s:
        user = await repo.get_or_create_user(s, "api:alice")
        await s.commit()
        user_id = user.id

    llm = FakeLLMClient(
        tool_responses=[
            LLMToolResponse(
                text="",
                tool_calls=[ToolCall("t1", "search_knowledge_base", {"query": "VPN"})],
                stop_reason="tool_use",
                model="fake",
                input_tokens=10,
                output_tokens=5,
            ),
            LLMToolResponse(
                text="",
                tool_calls=[
                    ToolCall(
                        "t2",
                        "create_ticket",
                        {
                            "category": "it",
                            "title": "Нужен конфиг VPN",
                            "description": "Выдайте профиль WireGuard",
                            "priority": "high",
                        },
                    )
                ],
                stop_reason="tool_use",
                model="fake",
                input_tokens=15,
                output_tokens=8,
            ),
            LLMToolResponse(
                text="Создал тикет #1 в IT-поддержку для выдачи конфига WireGuard.",
                tool_calls=[],
                stop_reason="end_turn",
                model="fake",
                input_tokens=20,
                output_tokens=12,
            ),
        ]
    )

    registry = ToolRegistry(session_factory, retriever)
    loop = AgentLoop(llm, registry, max_steps=5)
    res = await loop.run(
        [ChatMessage("user", "Как подключить VPN и создай сразу тикет")],
        ToolContext(user_id=user_id, role="employee"),
    )
    assert "тикет #1" in res.text
    assert (res.input_tokens, res.output_tokens) == (45, 25)
    assert [t.tool_name for t in res.executed_tools] == [
        "search_knowledge_base",
        "create_ticket",
    ]
    assert all(not t.is_error for t in res.executed_tools)
    assert res.sources == ["IT"]

    async with session_factory() as s:
        tickets = await repo.list_tickets_for_user(s, user_id)
        assert len(tickets) == 1 and tickets[0].title == "Нужен конфиг VPN"

    await qdrant.close()


async def test_agent_rbac_blocks_employee_and_allows_admin(session_factory):
    async with session_factory() as s:
        alice = await repo.get_or_create_user(s, "api:alice")
        bob = await repo.get_or_create_user(s, "api:bob")
        admin = await repo.get_or_create_user(s, "api:admin")
        admin.role = "admin"
        ticket = await repo.create_ticket(s, alice.id, "it", "VPN", "Не работает")
        await s.commit()
        alice_id, bob_id, admin_id, ticket_id = alice.id, bob.id, admin.id, ticket.id

    registry = ToolRegistry(session_factory)

    # Employee Bob cannot view Alice's ticket or update status.
    r_get = await registry.execute(
        ToolCall("c1", "get_ticket", {"ticket_id": ticket_id}),
        ToolContext(user_id=bob_id, role="employee"),
    )
    assert r_get.is_error is True

    r_upd = await registry.execute(
        ToolCall("c2", "update_ticket_status", {"ticket_id": ticket_id, "status": "resolved"}),
        ToolContext(user_id=alice_id, role="employee"),
    )
    assert r_upd.is_error is True

    # Admin can view and update status.
    r_admin_get = await registry.execute(
        ToolCall("c3", "get_ticket", {"ticket_id": ticket_id}),
        ToolContext(user_id=admin_id, role="admin"),
    )
    assert r_admin_get.is_error is False

    r_admin_upd = await registry.execute(
        ToolCall("c4", "update_ticket_status", {"ticket_id": ticket_id, "status": "resolved"}),
        ToolContext(user_id=admin_id, role="admin"),
    )
    assert r_admin_upd.is_error is False
    assert json.loads(r_admin_upd.result_json)["status"] == "resolved"


async def test_hr_lookup_hides_vacation_and_balance_reads_own_profile(session_factory):
    async with session_factory() as s:
        await seed_employees(s)
        demo = await repo.get_or_create_user(s, "api:demo")
        unlinked = await repo.get_or_create_user(s, "api:stranger")
        await s.commit()
        demo_id, unlinked_id = demo.id, unlinked.id

    registry = ToolRegistry(session_factory)

    lookup = await registry.execute(
        ToolCall("c1", "lookup_employee", {"query": "Соколов"}),
        ToolContext(user_id=unlinked_id, role="employee"),
    )
    assert lookup.is_error is False
    data = json.loads(lookup.result_json)
    assert len(data["employees"]) == 1
    assert "vacation_days_left" not in data["employees"][0]

    own = await registry.execute(
        ToolCall("c2", "get_my_vacation_balance", {}),
        ToolContext(user_id=demo_id, role="employee"),
    )
    assert own.is_error is False
    assert json.loads(own.result_json)["vacation_days_left"] == 18

    missing = await registry.execute(
        ToolCall("c3", "get_my_vacation_balance", {}),
        ToolContext(user_id=unlinked_id, role="employee"),
    )
    assert missing.is_error is True


async def test_invalid_args_and_unknown_tool_return_tool_error(session_factory):
    registry = ToolRegistry(session_factory)
    ctx = ToolContext(user_id=1, role="employee")

    bad_cat = await registry.execute(
        ToolCall("c1", "create_ticket", {"category": "invalid", "title": "x", "description": "y"}),
        ctx,
    )
    assert bad_cat.is_error is True

    unknown = await registry.execute(ToolCall("c2", "drop_database", {}), ctx)
    assert unknown.is_error is True


async def test_tool_registry_catches_unexpected_handler_exception():
    class _BrokenFactory:
        def __call__(self):
            raise RuntimeError("db connection lost")

    registry = ToolRegistry(_BrokenFactory())  # type: ignore[arg-type]
    res = await registry.execute(
        ToolCall("c1", "list_my_tickets", {}),
        ToolContext(user_id=1, role="employee"),
    )
    assert res.is_error is True
    assert "Внутренняя ошибка" in res.result_json


async def test_agent_loop_enforces_max_steps_with_tool_choice_none(session_factory):
    async with session_factory() as s:
        user = await repo.get_or_create_user(s, "api:alice")
        await s.commit()
        user_id = user.id

    llm = FakeLLMClient(
        tool_responses=[
            LLMToolResponse(
                text="",
                tool_calls=[ToolCall("t1", "list_my_tickets", {})],
                stop_reason="tool_use",
                model="fake",
                input_tokens=5,
                output_tokens=2,
            ),
            LLMToolResponse(
                text="",
                tool_calls=[ToolCall("t2", "list_my_tickets", {})],
                stop_reason="tool_use",
                model="fake",
                input_tokens=5,
                output_tokens=2,
            ),
            LLMToolResponse(
                text="У вас пока нет открытых тикетов.",
                tool_calls=[],
                stop_reason="end_turn",
                model="fake",
                input_tokens=6,
                output_tokens=4,
            ),
        ]
    )
    loop = AgentLoop(llm, ToolRegistry(session_factory), max_steps=2)
    res = await loop.run(
        [ChatMessage("user", "Мои тикеты")],
        ToolContext(user_id=user_id, role="employee"),
    )
    assert res.text == "У вас пока нет открытых тикетов."
    assert len(res.executed_tools) == 2
    # Final call forced tool_choice={"type": "none"}
    final_turns = llm.tool_calls_log[-1][1]
    assert llm.tool_calls_log[-1][3] == {"type": "none"}
    # Serialized Anthropic messages must strictly alternate user/assistant roles,
    # with the step-limit note attached inside the final tool_result user turn.
    serialized = [_serialize_turn(t) for t in final_turns]
    roles = [m["role"] for m in serialized]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    last_blocks = serialized[-1]["content"]
    assert last_blocks[0]["type"] == "tool_result"
    assert last_blocks[-1] == {"type": "text", "text": _STEP_LIMIT_NOTE}


async def test_agent_loop_preserves_executed_tools_on_mid_loop_llm_error(session_factory):
    async with session_factory() as s:
        user = await repo.get_or_create_user(s, "api:alice")
        await s.commit()
        user_id = user.id

    llm = FakeLLMClient(
        tool_responses=[
            LLMToolResponse(
                text="",
                tool_calls=[
                    ToolCall(
                        "t1",
                        "create_ticket",
                        {"category": "it", "title": "Тест", "description": "Описание"},
                    )
                ],
                stop_reason="tool_use",
                model="fake",
                input_tokens=5,
                output_tokens=2,
            )
        ]
    )

    orig = llm.complete_with_tools

    async def fail_on_second(system, turns, tools, *, tool_choice=None):
        if len(llm.tool_calls_log) >= 1:
            llm.fail = True
        return await orig(system, turns, tools, tool_choice=tool_choice)

    llm.complete_with_tools = fail_on_second  # type: ignore[method-assign]

    loop = AgentLoop(llm, ToolRegistry(session_factory), max_steps=3)
    with pytest.raises(AgentLLMError) as exc_info:
        await loop.run(
            [ChatMessage("user", "Создай тикет")],
            ToolContext(user_id=user_id, role="employee"),
        )
    assert len(exc_info.value.executed_tools) == 1
    assert exc_info.value.executed_tools[0].tool_name == "create_ticket"

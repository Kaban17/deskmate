from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from deskmate.db import repo
from deskmate.db.models import Employee, ToolCallRecord, User
from deskmate.db.seed import seed_employees

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
IDLE = timedelta(minutes=30)


async def test_message_stores_route_and_sources(session):
    user = await repo.get_or_create_user(session, "api:alice")
    dialog = await repo.get_or_create_active_dialog(session, user.id, T0, IDLE)
    msg = await repo.add_message(
        session,
        dialog.id,
        "assistant",
        "Отпуск составляет 28 дней.",
        model="m",
        prompt_version="rag/v1",
        route="knowledge",
        sources_json='["Отпуска и больничные"]',
        now=T0,
    )
    assert msg.route == "knowledge"
    assert msg.sources_json == '["Отпуска и больничные"]'


async def test_ticket_crud_and_filtering(session):
    alice = await repo.get_or_create_user(session, "api:alice")
    bob = await repo.get_or_create_user(session, "api:bob")

    t1 = await repo.create_ticket(
        session, alice.id, "it", "Не работает VPN", "WireGuard не подключается", priority="high"
    )
    t2 = await repo.create_ticket(
        session, alice.id, "office", "Сломался стул", "В переговорке 3B", priority="low"
    )
    t3 = await repo.create_ticket(session, bob.id, "hr", "Справка 2-НДФЛ", "Нужна за 2026 год")

    assert t1.status == "open" and t1.priority == "high"
    alice_tickets = await repo.list_tickets_for_user(session, alice.id)
    assert [t.id for t in alice_tickets] == [t2.id, t1.id]

    updated = await repo.update_ticket_status(session, t1.id, "in_progress")
    assert updated is not None and updated.status == "in_progress"
    assert await repo.update_ticket_status(session, 999999, "closed") is None

    in_prog = await repo.list_tickets_for_user(session, alice.id, status="in_progress")
    assert [t.id for t in in_prog] == [t1.id]

    fetched = await repo.get_ticket(session, t3.id)
    assert fetched is not None and fetched.user_id == bob.id


async def test_employee_lookup_escapes_wildcards_and_limits(session):
    for i in range(12):
        session.add(
            Employee(
                full_name=f"Сотрудник Тест {i}",
                email=f"test{i}@company.ru",
                department="Разработка",
                position="Инженер",
                vacation_days_left=10 + i,
                office_location="Москва, 4 этаж",
            )
        )
    session.add(
        Employee(
            full_name="Анна Иванова",
            email="a.ivanova@company.ru",
            department="HR",
            position="HR-партнёр",
            vacation_days_left=21,
            office_location="Москва, 2 этаж",
        )
    )
    await session.flush()

    by_name = await repo.search_employees(session, "иванова")
    assert [e.email for e in by_name] == ["a.ivanova@company.ru"]

    by_dept = await repo.search_employees(session, "разработка")
    assert len(by_dept) == 10  # capped by LIMIT 10

    # Wildcard characters must be escaped, not treated as match-all.
    assert await repo.search_employees(session, "%") == []
    assert await repo.search_employees(session, "_") == []


async def test_vacation_balance_by_user_id(session):
    user = await repo.get_or_create_user(session, "api:anna")
    assert await repo.get_employee_by_user_id(session, user.id) is None

    emp = Employee(
        user_id=user.id,
        full_name="Анна Смирнова",
        email="a.smirnova@company.ru",
        department="HR",
        position="HR",
        vacation_days_left=17,
        office_location="Москва",
    )
    session.add(emp)
    await session.flush()

    found = await repo.get_employee_by_user_id(session, user.id)
    assert found is not None and found.vacation_days_left == 17


async def test_tool_call_audit_allows_nullable_message_id(session):
    user = await repo.get_or_create_user(session, "api:alice")
    dialog = await repo.get_or_create_active_dialog(session, user.id, T0, IDLE)
    msg = await repo.add_message(session, dialog.id, "assistant", "Готово", now=T0)

    rec1 = await repo.add_tool_call(
        session,
        dialog.id,
        "create_ticket",
        '{"category": "it"}',
        '{"id": 1}',
        is_error=False,
        latency_ms=15,
        message_id=msg.id,
    )
    rec2 = await repo.add_tool_call(
        session,
        dialog.id,
        "create_ticket",
        '{"category": "it"}',
        '{"error": "boom"}',
        is_error=True,
        latency_ms=8,
        message_id=None,
    )
    assert rec1.message_id == msg.id and rec2.message_id is None
    count = await session.scalar(select(func.count(ToolCallRecord.id)))
    assert count == 2


async def test_seed_employees_is_idempotent_and_creates_demo_users(session):
    first = await seed_employees(session)
    second = await seed_employees(session)
    assert first > 0 and second == 0

    demo = await session.scalar(select(User).where(User.external_id == "api:demo"))
    admin = await session.scalar(select(User).where(User.external_id == "api:admin"))
    assert demo is not None and demo.role == "employee"
    assert admin is not None and admin.role == "admin"

    demo_emp = await repo.get_employee_by_user_id(session, demo.id)
    assert demo_emp is not None and demo_emp.vacation_days_left > 0

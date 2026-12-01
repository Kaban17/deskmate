from datetime import UTC, datetime, timedelta

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from deskmate.db.models import Dialog, Employee, Message, Ticket, ToolCallRecord, User


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


async def get_or_create_user(
    session: AsyncSession, external_id: str, full_name: str | None = None
) -> User:
    user = await session.scalar(select(User).where(User.external_id == external_id))
    if user is None:
        user = User(external_id=external_id, full_name=full_name)
        session.add(user)
        await session.flush()
    return user


async def get_or_create_active_dialog(
    session: AsyncSession, user_id: int, now: datetime, idle: timedelta
) -> Dialog:
    dialog = await session.scalar(
        select(Dialog).where(Dialog.user_id == user_id, Dialog.status == "active")
    )
    if dialog is not None:
        if now - dialog.last_message_at <= idle:
            return dialog
        dialog.status = "closed"
        await session.flush()  # free the partial unique index before inserting
    dialog = Dialog(user_id=user_id, status="active", started_at=now, last_message_at=now)
    session.add(dialog)
    await session.flush()
    return dialog


async def close_active_dialog(session: AsyncSession, user_id: int) -> int | None:
    return await session.scalar(
        update(Dialog)
        .where(Dialog.user_id == user_id, Dialog.status == "active")
        .values(status="closed")
        .returning(Dialog.id)
    )


async def add_message(
    session: AsyncSession,
    dialog_id: int,
    role: str,
    content: str,
    *,
    model: str | None = None,
    prompt_version: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: int | None = None,
    route: str | None = None,
    sources_json: str | None = None,
    now: datetime | None = None,
) -> Message:
    now = now or datetime.now(UTC)
    message = Message(
        dialog_id=dialog_id,
        role=role,
        content=content,
        created_at=now,
        model=model,
        prompt_version=prompt_version,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        route=route,
        sources_json=sources_json,
    )
    session.add(message)
    await session.execute(update(Dialog).where(Dialog.id == dialog_id).values(last_message_at=now))
    await session.flush()
    return message


async def recent_messages(session: AsyncSession, dialog_id: int, limit: int) -> list[Message]:
    rows = await session.scalars(
        select(Message)
        .where(Message.dialog_id == dialog_id)
        .order_by(Message.id.desc())
        .limit(limit)
    )
    return list(reversed(rows.all()))


async def create_ticket(
    session: AsyncSession,
    user_id: int,
    category: str,
    title: str,
    description: str,
    *,
    priority: str = "normal",
    now: datetime | None = None,
) -> Ticket:
    now = now or datetime.now(UTC)
    ticket = Ticket(
        user_id=user_id,
        category=category,
        title=title,
        description=description,
        status="open",
        priority=priority,
        created_at=now,
        updated_at=now,
    )
    session.add(ticket)
    await session.flush()
    return ticket


async def list_tickets_for_user(
    session: AsyncSession,
    user_id: int,
    *,
    status: str | None = None,
    limit: int = 20,
) -> list[Ticket]:
    stmt = select(Ticket).where(Ticket.user_id == user_id)
    if status is not None:
        stmt = stmt.where(Ticket.status == status)
    stmt = stmt.order_by(Ticket.id.desc()).limit(limit)
    return list((await session.scalars(stmt)).all())


async def get_ticket(session: AsyncSession, ticket_id: int) -> Ticket | None:
    return await session.scalar(select(Ticket).where(Ticket.id == ticket_id))


async def update_ticket_status(
    session: AsyncSession,
    ticket_id: int,
    status: str,
    *,
    now: datetime | None = None,
) -> Ticket | None:
    now = now or datetime.now(UTC)
    ticket = await get_ticket(session, ticket_id)
    if ticket is None:
        return None
    ticket.status = status
    ticket.updated_at = now
    await session.flush()
    return ticket


async def search_employees(session: AsyncSession, query: str, *, limit: int = 10) -> list[Employee]:
    cleaned = query.strip()
    if not cleaned:
        return []
    pattern = f"%{_escape_like(cleaned)}%"
    stmt = (
        select(Employee)
        .where(
            or_(
                Employee.full_name.ilike(pattern, escape="\\"),
                Employee.email.ilike(pattern, escape="\\"),
                Employee.department.ilike(pattern, escape="\\"),
            )
        )
        .order_by(Employee.full_name)
        .limit(limit)
    )
    return list((await session.scalars(stmt)).all())


async def get_employee_by_user_id(session: AsyncSession, user_id: int) -> Employee | None:
    return await session.scalar(select(Employee).where(Employee.user_id == user_id))


async def add_tool_call(
    session: AsyncSession,
    dialog_id: int,
    tool_name: str,
    arguments_json: str,
    result_json: str,
    *,
    is_error: bool = False,
    latency_ms: int = 0,
    message_id: int | None = None,
    now: datetime | None = None,
) -> ToolCallRecord:
    now = now or datetime.now(UTC)
    record = ToolCallRecord(
        dialog_id=dialog_id,
        message_id=message_id,
        tool_name=tool_name,
        arguments_json=arguments_json,
        result_json=result_json,
        is_error=is_error,
        latency_ms=latency_ms,
        created_at=now,
    )
    session.add(record)
    await session.flush()
    return record

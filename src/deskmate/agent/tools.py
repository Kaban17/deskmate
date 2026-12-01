import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from deskmate.db import repo
from deskmate.llm.base import ToolCall, ToolDefinition, ToolResult
from deskmate.rag.retriever import KnowledgeRetriever, RetrievalError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    user_id: int
    role: str


@dataclass(frozen=True)
class ExecutedToolCall:
    tool_name: str
    arguments_json: str
    result_json: str
    is_error: bool
    latency_ms: int
    result: ToolResult
    sources: tuple[str, ...] = ()


class _SearchKBArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class _CreateTicketArgs(BaseModel):
    category: Literal["it", "hr", "office", "other"]
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: Literal["low", "normal", "high"] = "normal"


class _ListMyTicketsArgs(BaseModel):
    status: Literal["open", "in_progress", "resolved", "closed"] | None = None


class _GetTicketArgs(BaseModel):
    ticket_id: int = Field(ge=1)


class _UpdateTicketStatusArgs(BaseModel):
    ticket_id: int = Field(ge=1)
    status: Literal["open", "in_progress", "resolved", "closed"]


class _LookupEmployeeArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200)


class _EmptyArgs(BaseModel):
    pass


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


class ToolRegistry:
    """Executes validated helpdesk, HR, and KB tools with short-lived DB sessions and RBAC."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        retriever: KnowledgeRetriever | None = None,
        *,
        rag_top_k: int = 5,
    ) -> None:
        self._session_factory = session_factory
        self._retriever = retriever
        self._rag_top_k = rag_top_k
        self._handlers: dict[
            str,
            tuple[
                type[BaseModel],
                str,
                Callable[[Any, ToolContext], Awaitable[tuple[Any, bool, tuple[str, ...]]]],
            ],
        ] = {
            "search_knowledge_base": (
                _SearchKBArgs,
                "Поиск по базе знаний компании (регламенты, отпуска, VPN, командировки, ИБ, ДМС).",
                self._search_kb,
            ),
            "create_ticket": (
                _CreateTicketArgs,
                "Создать новый тикет в службу поддержки (категории: it, hr, office, other).",
                self._create_ticket,
            ),
            "list_my_tickets": (
                _ListMyTicketsArgs,
                "Показать список тикетов текущего пользователя (с опциональным фильтром по статусу).",
                self._list_my_tickets,
            ),
            "get_ticket": (
                _GetTicketArgs,
                "Получить подробную информацию о тикете по его номеру.",
                self._get_ticket,
            ),
            "update_ticket_status": (
                _UpdateTicketStatusArgs,
                "Изменить статус тикета (доступно только администраторам).",
                self._update_ticket_status,
            ),
            "lookup_employee": (
                _LookupEmployeeArgs,
                "Найти сотрудника в корпоративном справочнике по имени, почте или отделу.",
                self._lookup_employee,
            ),
            "get_my_vacation_balance": (
                _EmptyArgs,
                "Узнать текущий остаток оплачиваемых дней отпуска для обратившегося сотрудника.",
                self._get_my_vacation_balance,
            ),
        }

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name=name,
                description=desc,
                input_schema=model.model_json_schema(),
            )
            for name, (model, desc, _) in self._handlers.items()
        ]

    async def execute(self, call: ToolCall, ctx: ToolContext) -> ExecutedToolCall:
        started = time.monotonic()
        args_json = _json(call.arguments)
        entry = self._handlers.get(call.name)
        if entry is None:
            payload = _json({"error": f"Неизвестный инструмент: {call.name}"})
            return ExecutedToolCall(
                tool_name=call.name,
                arguments_json=args_json,
                result_json=payload,
                is_error=True,
                latency_ms=int((time.monotonic() - started) * 1000),
                result=ToolResult(tool_use_id=call.id, content=payload, is_error=True),
            )

        model_cls, _, handler = entry
        try:
            parsed = model_cls.model_validate(call.arguments)
        except ValidationError as exc:
            payload = _json({"error": f"Некорректные параметры: {exc.errors()}"})
            return ExecutedToolCall(
                tool_name=call.name,
                arguments_json=args_json,
                result_json=payload,
                is_error=True,
                latency_ms=int((time.monotonic() - started) * 1000),
                result=ToolResult(tool_use_id=call.id, content=payload, is_error=True),
            )

        try:
            data, is_error, sources = await handler(parsed, ctx)
        except Exception:
            logger.exception("Tool %s raised an unexpected error", call.name)
            data = {"error": f"Внутренняя ошибка инструмента {call.name}."}
            is_error = True
            sources = ()
        payload = _json(data)
        return ExecutedToolCall(
            tool_name=call.name,
            arguments_json=args_json,
            result_json=payload,
            is_error=is_error,
            latency_ms=int((time.monotonic() - started) * 1000),
            result=ToolResult(tool_use_id=call.id, content=payload, is_error=is_error),
            sources=sources,
        )

    async def _search_kb(
        self, args: _SearchKBArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        if self._retriever is None:
            return {"error": "База знаний не подключена."}, True, ()
        try:
            chunks = await self._retriever.search(args.query, top_k=self._rag_top_k)
        except RetrievalError:
            return {"error": "База знаний временно недоступна."}, True, ()
        sources = tuple(dict.fromkeys(c.title for c in chunks if c.title))
        return (
            {
                "results": [
                    {
                        "title": c.title,
                        "section": c.section,
                        "source": c.source,
                        "content": c.content,
                    }
                    for c in chunks
                ]
            },
            False,
            sources,
        )

    async def _create_ticket(
        self, args: _CreateTicketArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        async with self._session_factory() as session:
            ticket = await repo.create_ticket(
                session,
                ctx.user_id,
                args.category,
                args.title,
                args.description,
                priority=args.priority,
            )
            await session.commit()
            return (
                {
                    "id": ticket.id,
                    "category": ticket.category,
                    "title": ticket.title,
                    "status": ticket.status,
                    "priority": ticket.priority,
                },
                False,
                (),
            )

    async def _list_my_tickets(
        self, args: _ListMyTicketsArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        async with self._session_factory() as session:
            tickets = await repo.list_tickets_for_user(session, ctx.user_id, status=args.status)
            return (
                {
                    "tickets": [
                        {
                            "id": t.id,
                            "category": t.category,
                            "title": t.title,
                            "status": t.status,
                            "priority": t.priority,
                        }
                        for t in tickets
                    ]
                },
                False,
                (),
            )

    async def _get_ticket(
        self, args: _GetTicketArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        async with self._session_factory() as session:
            ticket = await repo.get_ticket(session, args.ticket_id)
            if ticket is None:
                return {"error": f"Тикет #{args.ticket_id} не найден."}, True, ()
            if ctx.role != "admin" and ticket.user_id != ctx.user_id:
                return {"error": "Недостаточно прав для просмотра чужого тикета."}, True, ()
            return (
                {
                    "id": ticket.id,
                    "category": ticket.category,
                    "title": ticket.title,
                    "description": ticket.description,
                    "status": ticket.status,
                    "priority": ticket.priority,
                },
                False,
                (),
            )

    async def _update_ticket_status(
        self, args: _UpdateTicketStatusArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        if ctx.role != "admin":
            return {"error": "Изменять статус тикета могут только администраторы."}, True, ()
        async with self._session_factory() as session:
            ticket = await repo.update_ticket_status(session, args.ticket_id, args.status)
            if ticket is None:
                return {"error": f"Тикет #{args.ticket_id} не найден."}, True, ()
            await session.commit()
            return (
                {
                    "id": ticket.id,
                    "status": ticket.status,
                    "title": ticket.title,
                },
                False,
                (),
            )

    async def _lookup_employee(
        self, args: _LookupEmployeeArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        async with self._session_factory() as session:
            employees = await repo.search_employees(session, args.query, limit=10)
            # Never expose private fields such as `vacation_days_left` in directory lookups.
            return (
                {
                    "employees": [
                        {
                            "full_name": e.full_name,
                            "email": e.email,
                            "department": e.department,
                            "position": e.position,
                            "manager_name": e.manager_name,
                            "office_location": e.office_location,
                        }
                        for e in employees
                    ]
                },
                False,
                (),
            )

    async def _get_my_vacation_balance(
        self, args: _EmptyArgs, ctx: ToolContext
    ) -> tuple[Any, bool, tuple[str, ...]]:
        async with self._session_factory() as session:
            emp = await repo.get_employee_by_user_id(session, ctx.user_id)
            if emp is None:
                return (
                    {
                        "error": (
                            "Ваш аккаунт не привязан к HR-профилю. "
                            "Обратитесь в отдел кадров для привязки."
                        )
                    },
                    True,
                    (),
                )
            return (
                {
                    "full_name": emp.full_name,
                    "vacation_days_left": emp.vacation_days_left,
                },
                False,
                (),
            )

import asyncio
import json
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from deskmate.agent.loop import AgentLLMError, AgentLoop
from deskmate.agent.tools import ExecutedToolCall, ToolContext
from deskmate.cache.context import ContextStore
from deskmate.cache.llm_cache import LLMCache
from deskmate.config import Settings
from deskmate.db import repo
from deskmate.llm.base import ChatMessage, LLMClient
from deskmate.prompts import load_prompt
from deskmate.rag.retriever import KnowledgeRetriever, RetrievalError, RetrievedChunk
from deskmate.router.classifier import RequestRouter

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ChatResult:
    text: str
    dialog_id: int
    message_id: int
    cached: bool
    route: str = "general"
    sources: tuple[str, ...] = ()


def _format_rag_prompt(base_prompt: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return (
            f"{base_prompt}\n\n"
            "Фрагменты базы знаний: (релевантные фрагменты не найдены или база знаний "
            "временно недоступна)."
        )
    formatted = "\n\n---\n\n".join(f"[{c.title} — {c.section}]\n{c.content}" for c in chunks)
    return f"{base_prompt}\n\nФрагменты базы знаний:\n{formatted}"


class ChatService:
    """The chat logic shared by the REST API and the Telegram bot."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        llm: LLMClient,
        context: ContextStore,
        cache: LLMCache,
        settings: Settings,
        clock: Callable[[], datetime] = utcnow,
        *,
        router: RequestRouter | None = None,
        retriever: KnowledgeRetriever | None = None,
        agent: AgentLoop | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._llm = llm
        self._context = context
        self._cache = cache
        self._settings = settings
        # Loaded once so an unknown PROMPT_VERSION fails at startup, not on the first message.
        self._system_prompt = load_prompt(settings.prompt_version)
        self._rag_prompt = load_prompt("v1", category="rag") if retriever is not None else ""
        self._clock = clock
        self._router = router
        self._retriever = retriever
        self._agent = agent
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def handle_message(
        self, external_id: str, text: str, full_name: str | None = None
    ) -> ChatResult:
        async with self._locks[external_id]:
            return await self._handle(external_id, text, full_name)

    async def reset_dialog(self, external_id: str) -> None:
        async with self._locks[external_id]:
            async with self._session_factory() as session:
                user = await repo.get_or_create_user(session, external_id)
                dialog_id = await repo.close_active_dialog(session, user.id)
                await session.commit()
            if dialog_id is not None:
                await self._context.delete(dialog_id)

    async def _handle(self, external_id: str, text: str, full_name: str | None) -> ChatResult:
        settings = self._settings
        now = self._clock()

        # Transaction 1: the user message is kept even if the LLM call fails.
        async with self._session_factory() as session:
            user = await repo.get_or_create_user(session, external_id, full_name)
            dialog = await repo.get_or_create_active_dialog(
                session, user.id, now, timedelta(minutes=settings.dialog_idle_minutes)
            )
            await repo.add_message(session, dialog.id, "user", text, now=now)
            dialog_id = dialog.id
            user_id = user.id
            user_role = user.role
            await session.commit()

        try:
            return await self._answer(dialog_id, user_id, user_role, text)
        except BaseException:
            # The user message is in Postgres but not in the cached window; drop the window so
            # the next turn rebuilds it from Postgres. Cleanup only: the error always propagates.
            await self._context.delete(dialog_id)
            raise

    async def _record_orphaned_tool_calls(
        self, dialog_id: int, executed: list[ExecutedToolCall]
    ) -> None:
        if not executed:
            return
        async with self._session_factory() as session:
            for tc in executed:
                await repo.add_tool_call(
                    session,
                    dialog_id,
                    tc.tool_name,
                    tc.arguments_json,
                    tc.result_json,
                    is_error=tc.is_error,
                    latency_ms=tc.latency_ms,
                    message_id=None,
                    now=self._clock(),
                )
            await session.commit()

    async def _answer(self, dialog_id: int, user_id: int, user_role: str, text: str) -> ChatResult:
        settings = self._settings
        window = await self._build_window(dialog_id, text)

        started = time.monotonic()
        route = "general"
        search_query = text
        router_in = 0
        router_out = 0
        if self._router is not None:
            decision = await self._router.classify(window)
            route = decision.route
            search_query = decision.query or text
            router_in = decision.input_tokens
            router_out = decision.output_tokens

        cached = False
        cache_key: str | None = None
        model = settings.llm_model
        prompt_ver = settings.prompt_version
        input_tokens: int | None = None
        output_tokens: int | None = None
        sources: tuple[str, ...] = ()
        executed_tools: list[ExecutedToolCall] = []

        if route == "knowledge" and self._retriever is not None:
            try:
                chunks = await self._retriever.search(search_query, top_k=settings.rag_top_k)
            except RetrievalError:
                logger.warning("RAG retrieval failed; answering without KB context", exc_info=True)
                chunks = []
            rag_system = _format_rag_prompt(self._rag_prompt, chunks)
            response = await self._llm.complete(rag_system, window)
            answer = response.text
            model = response.model
            prompt_ver = "rag/v1"
            input_tokens = router_in + response.input_tokens
            output_tokens = router_out + response.output_tokens
            sources = tuple(dict.fromkeys(c.title for c in chunks if c.title))
        elif route == "action" and self._agent is not None:
            try:
                agent_res = await self._agent.run(
                    window, ToolContext(user_id=user_id, role=user_role)
                )
            except AgentLLMError as exc:
                try:
                    await self._record_orphaned_tool_calls(dialog_id, exc.executed_tools)
                except Exception:
                    logger.exception(
                        "Failed to record orphaned tool calls for dialog %s", dialog_id
                    )
                raise
            answer = agent_res.text
            model = agent_res.model or model
            prompt_ver = "agent/v1"
            input_tokens = router_in + agent_res.input_tokens
            output_tokens = router_out + agent_res.output_tokens
            sources = tuple(agent_res.sources)
            executed_tools = agent_res.executed_tools
        else:
            cache_key = LLMCache.key(settings.llm_model, settings.prompt_version, window)
            cached_answer = await self._cache.get(cache_key)
            if cached_answer is not None and not cached_answer.strip():
                cached_answer = None  # a blank answer is never valid, so treat it as a miss
            cached = cached_answer is not None
            if cached_answer is None:
                response = await self._llm.complete(self._system_prompt, window)
                answer = response.text
                model = response.model
                input_tokens = router_in + response.input_tokens
                output_tokens = router_out + response.output_tokens
            else:
                answer = cached_answer
                if self._router is not None:
                    input_tokens = router_in
                    output_tokens = router_out

        latency_ms = int((time.monotonic() - started) * 1000)
        sources_json = json.dumps(list(sources), ensure_ascii=False) if sources else None

        # Transaction 2: the assistant message and any executed tool call audit records.
        now = self._clock()
        async with self._session_factory() as session:
            message = await repo.add_message(
                session,
                dialog_id,
                "assistant",
                answer,
                model=model,
                prompt_version=prompt_ver,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=latency_ms,
                route=route,
                sources_json=sources_json,
                now=now,
            )
            message_id = message.id
            for tc in executed_tools:
                await repo.add_tool_call(
                    session,
                    dialog_id,
                    tc.tool_name,
                    tc.arguments_json,
                    tc.result_json,
                    is_error=tc.is_error,
                    latency_ms=tc.latency_ms,
                    message_id=message_id,
                    now=now,
                )
            await session.commit()

        await self._context.set(dialog_id, [*window, ChatMessage("assistant", answer)])
        if cache_key is not None and not cached:
            await self._cache.set(cache_key, answer)
        return ChatResult(answer, dialog_id, message_id, cached, route=route, sources=sources)

    async def _build_window(self, dialog_id: int, text: str) -> list[ChatMessage]:
        limit = self._settings.context_window
        window = await self._context.get(dialog_id)
        if window is None:
            async with self._session_factory() as session:
                rows = await repo.recent_messages(session, dialog_id, limit)
            window = [ChatMessage(m.role, m.content) for m in rows]  # type: ignore[arg-type]
        else:
            window = [*window, ChatMessage("user", text)]
        window = window[-limit:]
        while window and window[0].role == "assistant":
            window = window[1:]
        return window

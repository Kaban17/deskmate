import asyncio
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from deskmate.llm.base import (
    AgentTurn,
    ChatMessage,
    LLMError,
    LLMResponse,
    LLMToolResponse,
    ToolDefinition,
)


class FakeLLMClient:
    """Test double. `reply`, `fail`, `delay`, and `tool_responses` may be reassigned in tests."""

    def __init__(
        self,
        reply: str | Callable[[list[ChatMessage]], str] = "ответ",
        fail: bool = False,
        delay: float = 0.0,
        tool_responses: Iterable[LLMToolResponse] | None = None,
    ) -> None:
        self.reply = reply
        self.fail = fail
        self.delay = delay
        self.calls: list[tuple[str, list[ChatMessage]]] = []
        self.tool_responses: deque[LLMToolResponse] = deque(tool_responses or ())
        self.tool_calls_log: list[
            tuple[str, list[AgentTurn], list[ToolDefinition], dict[str, Any] | None]
        ] = []

    async def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
        self.calls.append((system, list(messages)))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise LLMError("fake LLM failure")
        text = self.reply(messages) if callable(self.reply) else self.reply
        return LLMResponse(text, "fake", 1, 1)

    async def complete_with_tools(
        self,
        system: str,
        turns: list[AgentTurn],
        tools: list[ToolDefinition],
        *,
        tool_choice: dict[str, Any] | None = None,
    ) -> LLMToolResponse:
        self.tool_calls_log.append((system, list(turns), list(tools), tool_choice))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise LLMError("fake LLM failure")
        if self.tool_responses:
            return self.tool_responses.popleft()
        text = self.reply([]) if callable(self.reply) else self.reply
        return LLMToolResponse(
            text=text,
            tool_calls=[],
            stop_reason="end_turn",
            model="fake",
            input_tokens=1,
            output_tokens=1,
        )

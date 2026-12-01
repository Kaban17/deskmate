from typing import Any

import anthropic
from anthropic import AsyncAnthropic

from deskmate.llm.base import (
    AgentTurn,
    AssistantToolCalls,
    ChatMessage,
    LLMError,
    LLMResponse,
    LLMToolResponse,
    ToolCall,
    ToolDefinition,
    ToolResults,
)


def _serialize_turn(turn: AgentTurn) -> dict[str, Any]:
    if isinstance(turn, ChatMessage):
        return {"role": turn.role, "content": turn.content}
    if isinstance(turn, AssistantToolCalls):
        blocks: list[dict[str, Any]] = []
        if turn.text.strip():
            blocks.append({"type": "text", "text": turn.text})
        for call in turn.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": dict(call.arguments) if call.arguments is not None else {},
                }
            )
        return {"role": "assistant", "content": blocks}
    if isinstance(turn, ToolResults):
        blocks: list[dict[str, Any]] = [
            {
                "type": "tool_result",
                "tool_use_id": r.tool_use_id,
                "content": r.content,
                "is_error": r.is_error,
            }
            for r in turn.results
        ]
        if turn.note and turn.note.strip():
            blocks.append({"type": "text", "text": turn.note})
        return {"role": "user", "content": blocks}
    raise TypeError(f"Unsupported turn type: {type(turn)!r}")


class ClaudeClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        client: AsyncAnthropic | None = None,
    ) -> None:
        self._client = client or AsyncAnthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    async def aclose(self) -> None:
        await self._client.close()

    async def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse:
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": m.role, "content": m.content} for m in messages],
            )
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc
        text = "".join(b.text for b in response.content if b.type == "text")
        if not text.strip():
            # An empty assistant turn cannot be sent to Telegram or back to the Messages API.
            raise LLMError("the model returned no text")
        return LLMResponse(
            text, response.model, response.usage.input_tokens, response.usage.output_tokens
        )

    async def complete_with_tools(
        self,
        system: str,
        turns: list[AgentTurn],
        tools: list[ToolDefinition],
        *,
        tool_choice: dict[str, Any] | None = None,
    ) -> LLMToolResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [_serialize_turn(t) for t in turns],
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.input_schema,
                }
                for t in tools
            ],
        }
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc

        text = "".join(b.text for b in response.content if b.type == "text")
        tool_calls = [
            ToolCall(
                id=b.id,
                name=b.name,
                arguments=dict(b.input) if isinstance(b.input, dict) else {},
            )
            for b in response.content
            if b.type == "tool_use"
        ]
        if not text.strip() and not tool_calls:
            raise LLMError("the model returned neither text nor tool calls")
        return LLMToolResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "end_turn",
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

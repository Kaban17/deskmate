from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    tool_use_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class AssistantToolCalls:
    text: str
    tool_calls: list[ToolCall]


@dataclass(frozen=True)
class ToolResults:
    results: list[ToolResult]
    note: str | None = None


type AgentTurn = ChatMessage | AssistantToolCalls | ToolResults


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMToolResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    model: str
    input_tokens: int
    output_tokens: int


class LLMError(Exception):
    """Raised when the LLM provider fails; callers never see SDK exceptions."""


class LLMClient(Protocol):
    async def complete(self, system: str, messages: list[ChatMessage]) -> LLMResponse: ...

    async def complete_with_tools(
        self,
        system: str,
        turns: list[AgentTurn],
        tools: list[ToolDefinition],
        *,
        tool_choice: dict[str, Any] | None = None,
    ) -> LLMToolResponse: ...

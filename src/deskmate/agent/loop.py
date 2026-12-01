from dataclasses import dataclass

from deskmate.agent.tools import ExecutedToolCall, ToolContext, ToolRegistry
from deskmate.llm.base import (
    AgentTurn,
    AssistantToolCalls,
    ChatMessage,
    LLMClient,
    LLMError,
    ToolResult,
    ToolResults,
)
from deskmate.prompts import load_prompt

_STEP_LIMIT_NOTE = (
    "Достигнут лимит шагов агента; сформулируй итоговый ответ на основе уже полученных данных."
)


class AgentLLMError(LLMError):
    """LLMError raised mid-agent-loop, carrying already-executed tool calls for auditing."""

    def __init__(self, message: str, executed_tools: list[ExecutedToolCall]) -> None:
        super().__init__(message)
        self.executed_tools = executed_tools


@dataclass(frozen=True)
class AgentResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    executed_tools: list[ExecutedToolCall]
    sources: list[str]


class AgentLoop:
    """Bounded multi-step tool-calling loop."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        *,
        max_steps: int = 5,
        prompt_version: str = "v1",
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._max_steps = max(1, max_steps)
        self._system_prompt = load_prompt(prompt_version, category="agent")

    async def run(self, window: list[ChatMessage], ctx: ToolContext) -> AgentResult:
        turns: list[AgentTurn] = list(window)
        tools = self._registry.definitions
        executed: list[ExecutedToolCall] = []
        sources: list[str] = []
        total_in = 0
        total_out = 0
        model = ""

        for step in range(self._max_steps):
            try:
                resp = await self._llm.complete_with_tools(self._system_prompt, turns, tools)
            except LLMError as exc:
                raise AgentLLMError(str(exc), executed) from exc

            total_in += resp.input_tokens
            total_out += resp.output_tokens
            model = resp.model

            if not resp.tool_calls:
                return AgentResult(
                    text=resp.text,
                    model=model,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    executed_tools=executed,
                    sources=list(dict.fromkeys(sources)),
                )

            turns.append(AssistantToolCalls(text=resp.text, tool_calls=resp.tool_calls))
            results: list[ToolResult] = []
            for call in resp.tool_calls:
                record = await self._registry.execute(call, ctx)
                executed.append(record)
                sources.extend(record.sources)
                results.append(record.result)
            note = _STEP_LIMIT_NOTE if step == self._max_steps - 1 else None
            turns.append(ToolResults(results=results, note=note))

        # Step cap reached while tools were still requested: force one final text-only answer.
        # Note: all tool_use calls from the last step already received their paired tool_results,
        # and the step-limit note was attached to that same user turn to preserve role alternation.
        try:
            final_resp = await self._llm.complete_with_tools(
                self._system_prompt,
                turns,
                tools,
                tool_choice={"type": "none"},
            )
        except LLMError as exc:
            raise AgentLLMError(str(exc), executed) from exc

        total_in += final_resp.input_tokens
        total_out += final_resp.output_tokens
        return AgentResult(
            text=final_resp.text or _STEP_LIMIT_NOTE,
            model=final_resp.model or model,
            input_tokens=total_in,
            output_tokens=total_out,
            executed_tools=executed,
            sources=list(dict.fromkeys(sources)),
        )

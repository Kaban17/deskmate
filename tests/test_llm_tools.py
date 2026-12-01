from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx2 as httpx
import pytest

from deskmate.llm.base import (
    AssistantToolCalls,
    ChatMessage,
    LLMError,
    LLMToolResponse,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolResults,
)
from deskmate.llm.claude import ClaudeClient
from deskmate.llm.fake import FakeLLMClient
from deskmate.prompts import load_prompt


def stub_tool_sdk(
    *,
    text_blocks=(),
    tool_uses=(),
    stop_reason="end_turn",
    input_tokens=10,
    output_tokens=5,
    model="claude-sonnet-5-5",
    raises=None,
):
    sdk = MagicMock()
    if raises is not None:
        sdk.messages.create = AsyncMock(side_effect=raises)
        return sdk
    content = []
    for text in text_blocks:
        block = MagicMock()
        block.type = "text"
        block.text = text
        content.append(block)
    for tu in tool_uses:
        block = MagicMock()
        block.type = "tool_use"
        block.id = tu["id"]
        block.name = tu["name"]
        block.input = tu["input"]
        content.append(block)
    response = MagicMock()
    response.content = content
    response.stop_reason = stop_reason
    response.model = model
    response.usage.input_tokens = input_tokens
    response.usage.output_tokens = output_tokens
    sdk.messages.create = AsyncMock(return_value=response)
    return sdk


SAMPLE_TOOL = ToolDefinition(
    name="get_my_vacation_balance",
    description="Return remaining vacation days.",
    input_schema={"type": "object", "properties": {}, "required": []},
)


async def test_claude_complete_with_tools_maps_tool_use_without_text():
    sdk = stub_tool_sdk(
        tool_uses=[{"id": "toolu_1", "name": "get_my_vacation_balance", "input": {}}],
        stop_reason="tool_use",
        input_tokens=20,
        output_tokens=8,
    )
    client = ClaudeClient("k", "claude-sonnet-5-5", 1024, client=sdk)
    resp = await client.complete_with_tools(
        "agent sys",
        [ChatMessage("user", "Сколько дней отпуска осталось?")],
        [SAMPLE_TOOL],
    )
    assert resp == LLMToolResponse(
        text="",
        tool_calls=[ToolCall(id="toolu_1", name="get_my_vacation_balance", arguments={})],
        stop_reason="tool_use",
        model="claude-sonnet-5-5",
        input_tokens=20,
        output_tokens=8,
    )
    kwargs = sdk.messages.create.await_args.kwargs
    assert kwargs["tools"] == [
        {
            "name": "get_my_vacation_balance",
            "description": "Return remaining vacation days.",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        }
    ]
    assert "tool_choice" not in kwargs


async def test_claude_complete_with_tools_serializes_history_and_tool_choice():
    sdk = stub_tool_sdk(text_blocks=["У вас осталось 14 дней отпуска."], stop_reason="end_turn")
    client = ClaudeClient("k", "claude-sonnet-5-5", 1024, client=sdk)
    turns = [
        ChatMessage("user", "Сколько дней?"),
        AssistantToolCalls(
            text="",
            tool_calls=[ToolCall(id="toolu_1", name="get_my_vacation_balance", arguments={})],
        ),
        ToolResults(results=[ToolResult(tool_use_id="toolu_1", content='{"days": 14}')]),
    ]
    resp = await client.complete_with_tools(
        "agent sys", turns, [SAMPLE_TOOL], tool_choice={"type": "none"}
    )
    assert resp.text == "У вас осталось 14 дней отпуска."
    assert resp.tool_calls == []
    kwargs = sdk.messages.create.await_args.kwargs
    assert kwargs["tool_choice"] == {"type": "none"}
    # AssistantToolCalls with empty text must NOT emit an empty text block.
    assert kwargs["messages"][1] == {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_my_vacation_balance",
                "input": {},
            }
        ],
    }
    assert kwargs["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": '{"days": 14}',
                "is_error": False,
            }
        ],
    }


async def test_claude_complete_with_tools_rejects_empty_text_and_no_tools():
    sdk = stub_tool_sdk(text_blocks=["   "], tool_uses=[])
    client = ClaudeClient("k", "m", 100, client=sdk)
    with pytest.raises(LLMError):
        await client.complete_with_tools("sys", [ChatMessage("user", "hi")], [SAMPLE_TOOL])


async def test_claude_complete_with_tools_wraps_api_error():
    sdk = stub_tool_sdk(
        raises=anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))
    )
    client = ClaudeClient("k", "m", 100, client=sdk)
    with pytest.raises(LLMError):
        await client.complete_with_tools("sys", [ChatMessage("user", "hi")], [SAMPLE_TOOL])


async def test_fake_complete_with_tools_pops_scripted_responses():
    r1 = LLMToolResponse(
        text="",
        tool_calls=[ToolCall("t1", "get_my_vacation_balance", {})],
        stop_reason="tool_use",
        model="fake",
        input_tokens=5,
        output_tokens=3,
    )
    r2 = LLMToolResponse(
        text="14 дней",
        tool_calls=[],
        stop_reason="end_turn",
        model="fake",
        input_tokens=7,
        output_tokens=4,
    )
    llm = FakeLLMClient(tool_responses=[r1, r2])
    assert await llm.complete_with_tools("s", [ChatMessage("user", "q")], [SAMPLE_TOOL]) == r1
    assert await llm.complete_with_tools("s", [ChatMessage("user", "q")], [SAMPLE_TOOL]) == r2
    assert len(llm.tool_calls_log) == 2


async def test_fake_complete_with_tools_can_fail():
    llm = FakeLLMClient(fail=True)
    with pytest.raises(LLMError):
        await llm.complete_with_tools("s", [ChatMessage("user", "q")], [SAMPLE_TOOL])


def test_load_prompt_supports_category(tmp_path):
    (tmp_path / "router").mkdir()
    (tmp_path / "router" / "v1.md").write_text("  router prompt  \n", encoding="utf-8")
    assert load_prompt("v1", category="router", root=tmp_path) == "router prompt"

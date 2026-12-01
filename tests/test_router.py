import pytest

from deskmate.llm.base import ChatMessage, LLMError
from deskmate.llm.fake import FakeLLMClient
from deskmate.router.classifier import RequestRouter


@pytest.mark.parametrize(
    "payload,expected_route,expected_query",
    [
        ('{"route": "general", "query": null, "reason": "greeting"}', "general", None),
        (
            '{"route": "knowledge", "query": "длительность ежегодного отпуска", "reason": "policy"}',
            "knowledge",
            "длительность ежегодного отпуска",
        ),
        (
            '```json\n{"route": "action", "query": null, "reason": "create ticket"}\n```',
            "action",
            None,
        ),
    ],
)
async def test_router_parses_valid_routes_and_query(payload, expected_route, expected_query):
    router = RequestRouter(FakeLLMClient(reply=payload))
    decision = await router.classify([ChatMessage("user", "Привет")])
    assert decision.route == expected_route
    assert decision.query == expected_query
    assert decision.input_tokens == 1 and decision.output_tokens == 1


@pytest.mark.parametrize(
    "bad_output",
    [
        "not json at all",
        '{"route": "unknown_route"}',
        "[1, 2, 3]",
    ],
)
async def test_router_falls_back_to_knowledge_on_invalid_output(bad_output, caplog):
    router = RequestRouter(FakeLLMClient(reply=bad_output))
    decision = await router.classify([ChatMessage("user", "Сколько дней?")])
    assert decision.route == "knowledge"
    assert decision.query is None
    assert "falling back to knowledge" in caplog.text


async def test_router_propagates_llm_error():
    router = RequestRouter(FakeLLMClient(fail=True))
    with pytest.raises(LLMError):
        await router.classify([ChatMessage("user", "Привет")])

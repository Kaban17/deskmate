import json
import logging
import re
from dataclasses import dataclass
from typing import Literal

from deskmate.llm.base import ChatMessage, LLMClient
from deskmate.prompts import load_prompt

logger = logging.getLogger(__name__)

type Route = Literal["general", "knowledge", "action"]
_VALID_ROUTES = frozenset({"general", "knowledge", "action"})
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    query: str | None
    reason: str
    input_tokens: int
    output_tokens: int


class RequestRouter:
    """Classifies a dialog window into `general`, `knowledge`, or `action`."""

    def __init__(self, llm: LLMClient, *, prompt_version: str = "v1") -> None:
        self._llm = llm
        self._system_prompt = load_prompt(prompt_version, category="router")

    async def classify(self, window: list[ChatMessage]) -> RouteDecision:
        # Send only recent turns (last 6 messages) to keep routing cheap and focused.
        recent = window[-6:]
        while recent and recent[0].role == "assistant":
            recent = recent[1:]
        response = await self._llm.complete(self._system_prompt, recent)
        raw = _FENCE_RE.sub("", response.text.strip()).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Router returned malformed JSON; falling back to knowledge")
            return RouteDecision(
                route="knowledge",
                query=None,
                reason="fallback: malformed JSON",
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )

        route = data.get("route") if isinstance(data, dict) else None
        if route not in _VALID_ROUTES:
            logger.warning("Router returned unknown route %r; falling back to knowledge", route)
            return RouteDecision(
                route="knowledge",
                query=None,
                reason=f"fallback: unknown route {route!r}",
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )

        query_raw = data.get("query")
        query = query_raw.strip() if isinstance(query_raw, str) and query_raw.strip() else None
        reason_raw = data.get("reason")
        reason = reason_raw.strip() if isinstance(reason_raw, str) else ""
        return RouteDecision(
            route=route,
            query=query,
            reason=reason,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

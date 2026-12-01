# LLM Tool-Calling Interface and Stage 2 Config

## Why it is built this way

- **Separate `complete_with_tools` alongside `complete`**: keeping `complete(system, messages)` untouched preserves backward compatibility with simple chat/router/RAG calls and existing Stage 1 tests, while `complete_with_tools` models the richer multi-block turn structure (`ChatMessage`, `AssistantToolCalls`, `ToolResults`) needed by an agent loop.
- **Provider-agnostic dataclasses over raw SDK payloads**: the agent loop never imports `anthropic` types. `ClaudeClient` translates between internal dataclasses and Anthropic's `tool_use`/`tool_result` content blocks, enforcing API invariants in one place (omitting empty text blocks, always sending `{}` for parameterless tool inputs, allowing empty text when `tool_calls` is non-empty).
- **Scriptable `FakeLLMClient`**: accepting a queue of `LLMToolResponse` objects makes multi-step agent loops and edge cases (step caps, tool errors, retries) 100% deterministic in unit tests without hitting any live LLM.
- **Category-aware prompt loader**: `load_prompt(version, category="system")` keeps all Stage 1 callers working while letting Stage 2 version `router`, `rag`, and `agent` prompts under the same `prompts/` directory.
- **Blank `ADMIN_API_KEY` normalization**: treating empty/whitespace `ADMIN_API_KEY=` in `.env` as `None` prevents accidental auth lockouts when `.env` is copied from `.env.example`.

## What an interviewer might ask

1. **Why not just return raw provider JSON dicts from `LLMClient`?**
   Provider schemas differ subtly (Anthropic puts `tool_result` blocks inside a `user` message; OpenAI uses `role: "tool"` messages). Translating at the adapter boundary keeps the agent loop decoupled from the vendor SDK and trivial to test or port.

2. **What Anthropic Messages API edge cases do you have to handle in tool-calling loops?**
   Three common ones: (a) every `tool_use` block must be immediately followed by a matching `tool_result` block with the same `tool_use_id`, otherwise the API returns 400; (b) empty text blocks (`{"type": "text", "text": ""}`) are rejected, so only non-blank text is emitted alongside `tool_use`; (c) tool `input` must always be a JSON object (`{}`), never `null`.

3. **Why keep `Settings.prompt_version` defaulting to `v1` while `.env.example` uses `v2`?**
   Prompt versions are explicit configuration, not silent code changes. Keeping `v1` as the code default preserves backward compatibility for existing tests and deployments that pin no env var, while new deployments opt into `v2` via `.env` / Compose.

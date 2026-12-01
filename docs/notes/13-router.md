# Request Router and Stage 2 Prompts

## Why it is built this way

- **LLM classifier with strict JSON output**: a dedicated `RequestRouter` cleanly separates intent routing (`general`, `knowledge`, `action`) from answer generation, keeping `general` turns fast and cacheable in Redis while ensuring `knowledge` and `action` turns get the right pipeline and never pollute `LLMCache`.
- **Zero-extra-call follow-up query rewriting**: the router already inspects the recent dialog window (`window[-6:]`), so asking it for an optional standalone Russian `query` field when `route == "knowledge"` solves multi-turn RAG follow-ups ("А сколько дней?") without a separate query-rewriter LLM call.
- **Safe fallback to `knowledge`**: if the LLM returns malformed JSON or an unknown label, the router logs a warning and falls back to `knowledge` (read-only and grounded) rather than crashing the request or triggering side-effecting agent tools.
- **Versioned category prompts**: `prompts/system/v2.md`, `prompts/router/v1.md`, `prompts/rag/v1.md`, and `prompts/agent/v1.md` live as plain Markdown files, loaded at startup so a missing prompt fails fast.

## What an interviewer might ask

1. **Why not just give every request to the tool-calling agent and skip the router?**
   A router cuts latency, token cost, and failure surface: `general` turns skip tool schemas and hit Redis `LLMCache`, `knowledge` turns run deterministic hybrid RAG without waiting for the model to decide whether to call `search_knowledge_base`, and only true operational/personal turns enter the multi-step agent loop.

2. **How do you handle multi-turn follow-up questions in RAG?**
   The router receives the last few turns of dialog history and emits a standalone search `query` alongside `route: "knowledge"`. If the user asks "А сколько дней?" after discussing vacation, the retriever searches for `"длительность ежегодного отпуска"` instead of the ambiguous literal string.

3. **Why fall back to `knowledge` instead of `action` on malformed router output?**
   `knowledge` is strictly read-only, whereas `action` can create tickets or mutate state. Failing safe to a read-only path prevents unintended side effects.

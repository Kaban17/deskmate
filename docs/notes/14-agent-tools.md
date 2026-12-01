# Tool-Calling Agent Loop and RBAC Tools

## Why it is built this way

- **Short-lived DB sessions per tool call**: `ToolRegistry` receives `session_factory` instead of an open `AsyncSession`. Each DB tool opens, flushes, and commits its own short transaction so a slow LLM HTTP call never holds a Postgres connection or lock open.
- **Pydantic `Literal` argument validation**: every tool's schema is generated directly from its Pydantic model (`model_json_schema()`), and incoming LLM arguments are validated before touching Postgres. Bad enum values or missing fields become `ToolResult(is_error=True)` so the LLM can self-correct instead of triggering a database `IntegrityError`.
- **RBAC and privacy enforced in code, not just prompts**: `update_ticket_status` rejects `role != "admin"`, `get_ticket` checks ownership for non-admins, and `lookup_employee` projects only public directory fields (never `vacation_days_left`). Prompt instructions are advisory; code checks are the security boundary.
- **Bounded loop with Anthropic-safe termination**: `AgentLoop` caps iterations at `AGENT_MAX_STEPS`. Because every `tool_use` block receives its paired `tool_result` immediately, hitting the cap cleanly forces one final summary call with `tool_choice={"type": "none"}` without violating Anthropic's paired-block requirement.
- **Audit trail even on mid-loop failure**: if the LLM fails after a side-effecting tool already ran, `AgentLLMError` carries `executed_tools` so `ChatService` can still write the `tool_calls` audit rows with `message_id = NULL`.

## What an interviewer might ask

1. **Why not pass `AsyncSession` into `AgentLoop` and commit everything at the end?**
   An agent loop can make 3–5 sequential LLM API calls taking several seconds each. Holding a Postgres transaction open across network I/O exhausts the connection pool under concurrency and keeps row locks alive far longer than necessary.

2. **How do you prevent prompt injection from letting a regular employee close someone else's ticket or read their vacation balance?**
   Authorization is enforced inside `ToolRegistry` using `ToolContext(user_id, role)` sourced from Postgres, never from LLM arguments. `get_my_vacation_balance` takes no `user_id` parameter at all, `lookup_employee` omits `vacation_days_left` from its response, and `update_ticket_status` checks `ctx.role == "admin"`.

3. **How do you stop a tool-calling agent from looping forever?**
   `AgentLoop` enforces a hard `AGENT_MAX_STEPS` cap. When reached, it appends a step-limit note and makes one final call with `tool_choice={"type": "none"}` so the user always gets a coherent answer.

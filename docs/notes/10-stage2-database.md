# Stage 2 Database Schema and HR Seed

## Why it is built this way

- **Additive migration `0002`**: adds `tickets`, `employees`, and `tool_calls` plus nullable `messages.route` and `messages.sources_json` without touching existing Stage 1 rows or constraints.
- **Check constraints for enum-like columns**: `tickets.category`, `tickets.status`, `tickets.priority`, and `messages.route` use SQL `CHECK` constraints rather than Postgres `ENUM` types so adding a new category or status later is a simple constraint update, matching Stage 1's pattern.
- **Explicit FK indexes**: Postgres does not create indexes on foreign keys automatically, so `0002` adds `ix_tickets_user_id_created_at`, `ix_tool_calls_dialog_id`, and `ix_tool_calls_message_id` for fast per-user ticket listings and audit lookups.
- **Nullable `tool_calls.message_id`**: if an agent executes a side-effecting tool (such as `create_ticket`) and the next LLM call fails, the audit row can still be saved with `message_id = NULL` instead of losing the trace.
- **Escaped `ILIKE` + `LIMIT 10` on HR search**: escaping `%` and `_` prevents a user (or prompt-injected tool call) from dumping the entire employee table with `"%"`.
- **Idempotent `seed_employees`**: checks by unique `email` and `external_id` so it is safe to run on every container startup, and links `api:demo` (employee) and `api:admin` (admin) so live smoke tests can exercise vacation balance and RBAC immediately.

## What an interviewer might ask

1. **Why make `tool_calls.message_id` nullable?**
   Because tool execution happens *before* the final assistant message is committed. If the agent creates a ticket on step 1 and the LLM times out on step 2, there is no assistant `message_id`, yet the side effect happened and must remain auditable.

2. **Why escape `%` and `_` in `ILIKE` when SQLAlchemy already parameterizes queries?**
   Parameterized queries prevent SQL injection, not wildcard abuse. Without escaping, a query of `"%"` matches every row in `employees`, bypassing the intent of a targeted directory lookup.

3. **Why keep `employees.user_id` nullable and separate from `users`?**
   An HR directory lists all staff, including people who have never messaged the bot. Keeping `user_id` nullable lets the directory exist independently and link chat accounts (`tg:...` or `api:...`) as employees onboard.

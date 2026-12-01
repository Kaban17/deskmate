"""stage 2 intelligence: tickets, employees, tool_calls, message route/sources

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-01
"""

import sqlalchemy as sa

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("route", sa.String(16), nullable=True))
    op.add_column("messages", sa.Column("sources_json", sa.Text(), nullable=True))
    op.create_check_constraint(
        "ck_messages_route",
        "messages",
        "route IS NULL OR route IN ('general', 'knowledge', 'action')",
    )

    op.create_table(
        "tickets",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("category", sa.String(16), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="open"),
        sa.Column("priority", sa.String(16), nullable=False, server_default="normal"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "category IN ('it', 'hr', 'office', 'other')", name="ck_tickets_category"
        ),
        sa.CheckConstraint(
            "status IN ('open', 'in_progress', 'resolved', 'closed')", name="ck_tickets_status"
        ),
        sa.CheckConstraint("priority IN ('low', 'normal', 'high')", name="ck_tickets_priority"),
    )
    op.create_index("ix_tickets_user_id_created_at", "tickets", ["user_id", "created_at"])

    op.create_table(
        "employees",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("full_name", sa.String(256), nullable=False),
        sa.Column("email", sa.String(256), nullable=False),
        sa.Column("department", sa.String(128), nullable=False),
        sa.Column("position", sa.String(128), nullable=False),
        sa.Column("manager_name", sa.String(256), nullable=True),
        sa.Column("vacation_days_left", sa.Integer(), nullable=False, server_default="28"),
        sa.Column("office_location", sa.String(128), nullable=False),
        sa.UniqueConstraint("user_id", name="uq_employees_user_id"),
        sa.UniqueConstraint("email", name="uq_employees_email"),
    )

    op.create_table(
        "tool_calls",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("dialog_id", sa.Integer(), sa.ForeignKey("dialogs.id"), nullable=False),
        sa.Column("message_id", sa.Integer(), sa.ForeignKey("messages.id"), nullable=True),
        sa.Column("tool_name", sa.String(64), nullable=False),
        sa.Column("arguments_json", sa.Text(), nullable=False),
        sa.Column("result_json", sa.Text(), nullable=False),
        sa.Column("is_error", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_tool_calls_dialog_id", "tool_calls", ["dialog_id"])
    op.create_index("ix_tool_calls_message_id", "tool_calls", ["message_id"])


def downgrade() -> None:
    op.drop_index("ix_tool_calls_message_id", table_name="tool_calls")
    op.drop_index("ix_tool_calls_dialog_id", table_name="tool_calls")
    op.drop_table("tool_calls")
    op.drop_table("employees")
    op.drop_index("ix_tickets_user_id_created_at", table_name="tickets")
    op.drop_table("tickets")
    op.drop_constraint("ck_messages_route", "messages", type_="check")
    op.drop_column("messages", "sources_json")
    op.drop_column("messages", "route")

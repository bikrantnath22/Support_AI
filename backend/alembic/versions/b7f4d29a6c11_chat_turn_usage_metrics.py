"""Link model calls to chat turns for operational reporting.

Revision ID: b7f4d29a6c11
Revises: e4c8b2f17d90
Create Date: 2026-11-25

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b7f4d29a6c11"
down_revision: Union[str, Sequence[str], None] = "e4c8b2f17d90"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "chat_turn_usage",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=True),
        sa.Column("session_id", sa.Uuid(), nullable=True),
        sa.Column("route", sa.String(length=40), nullable=True),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["users.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["session_id"], ["chat_sessions.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_chat_turn_usage_customer_id",
        "chat_turn_usage",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_chat_turn_usage_session_id",
        "chat_turn_usage",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_chat_turn_usage_created_at",
        "chat_turn_usage",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_chat_turn_usage_route_created_at",
        "chat_turn_usage",
        ["route", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_chat_turn_usage_outcome_created_at",
        "chat_turn_usage",
        ["outcome", "created_at"],
        unique=False,
    )

    op.add_column(
        "model_usage_events",
        sa.Column("turn_id", sa.Uuid(), nullable=True),
    )
    op.create_foreign_key(
        "fk_model_usage_events_turn_id_chat_turn_usage",
        "model_usage_events",
        "chat_turn_usage",
        ["turn_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_index(
        "ix_model_usage_events_turn_id",
        "model_usage_events",
        ["turn_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_model_usage_events_turn_id",
        table_name="model_usage_events",
    )
    op.drop_constraint(
        "fk_model_usage_events_turn_id_chat_turn_usage",
        "model_usage_events",
        type_="foreignkey",
    )
    op.drop_column("model_usage_events", "turn_id")

    op.drop_index(
        "ix_chat_turn_usage_outcome_created_at",
        table_name="chat_turn_usage",
    )
    op.drop_index(
        "ix_chat_turn_usage_route_created_at",
        table_name="chat_turn_usage",
    )
    op.drop_index(
        "ix_chat_turn_usage_created_at",
        table_name="chat_turn_usage",
    )
    op.drop_index(
        "ix_chat_turn_usage_session_id",
        table_name="chat_turn_usage",
    )
    op.drop_index(
        "ix_chat_turn_usage_customer_id",
        table_name="chat_turn_usage",
    )
    op.drop_table("chat_turn_usage")

"""Store production model usage for admin reporting.

Revision ID: e4c8b2f17d90
Revises: 388722168176
Create Date: 2026-11-24

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e4c8b2f17d90"
down_revision: Union[str, Sequence[str], None] = "388722168176"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "model_usage_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("customer_id", sa.Uuid(), nullable=True),
        sa.Column("session_id", sa.Uuid(), nullable=True),
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("agent_name", sa.String(length=60), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column(
            "usage_available",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error_type", sa.String(length=120), nullable=True),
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
        "ix_model_usage_events_customer_id",
        "model_usage_events",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        "ix_model_usage_events_session_id",
        "model_usage_events",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_model_usage_created_at",
        "model_usage_events",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_model_usage_model_created_at",
        "model_usage_events",
        ["model_name", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_model_usage_agent_created_at",
        "model_usage_events",
        ["agent_name", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_model_usage_agent_created_at",
        table_name="model_usage_events",
    )
    op.drop_index(
        "ix_model_usage_model_created_at",
        table_name="model_usage_events",
    )
    op.drop_index(
        "ix_model_usage_created_at",
        table_name="model_usage_events",
    )
    op.drop_index(
        "ix_model_usage_events_session_id",
        table_name="model_usage_events",
    )
    op.drop_index(
        "ix_model_usage_events_customer_id",
        table_name="model_usage_events",
    )
    op.drop_table("model_usage_events")

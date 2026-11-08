import enum
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class EvalStatus(str, enum.Enum):
    running = "running"
    completed = "completed"
    failed = "failed"


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120))
    dataset_name: Mapped[str] = mapped_column(String(120), index=True)
    dataset_version: Mapped[str] = mapped_column(String(40))
    git_commit: Mapped[str | None] = mapped_column(String(40))
    num_cases: Mapped[int] = mapped_column(Integer, default=0)

    config: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)   # chunk size, k, reranker, model, prompt version
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)  # recall@5, mrr, faithfulness, p95 latency...

    status: Mapped[EvalStatus] = mapped_column(
        Enum(EvalStatus, native_enum=False, length=20), default=EvalStatus.running
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"))
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class RefundPolicy(Base):
    """Deterministic business rules governing refunds, cancellations, and approval limits."""

    __tablename__ = "refund_policies"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    refund_window_days: Mapped[int] = mapped_column(Integer, default=30)
    staff_approval_limit: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("5000.00"),
    )
    allow_refund_statuses: Mapped[list[str]] = mapped_column(
        JSONB,
        default=lambda: ["delivered"],
    )
    allow_cancel_statuses: Mapped[list[str]] = mapped_column(
        JSONB,
        default=lambda: ["placed"],
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

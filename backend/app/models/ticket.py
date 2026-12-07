import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, ForeignKey, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class TicketStatus(str, enum.Enum):
    open = "open"
    pending_assignment = "pending_assignment"   # AI gave up, waiting for an admin
    in_progress = "in_progress"
    waiting_customer = "waiting_customer"
    resolved = "resolved"
    closed = "closed"


class TicketType(str, enum.Enum):
    general = "general"
    action_request = "action_request"


class TicketPriority(str, enum.Enum):
    low = "low"
    medium = "medium"
    high = "high"
    urgent = "urgent"


class EscalationReason(str, enum.Enum):
    user_requested = "user_requested"
    unsupported_action = "unsupported_action"
    low_confidence = "low_confidence"
    critic_rejected = "critic_rejected"
    tool_failure = "tool_failure"
    sensitive_topic = "sensitive_topic"
    clarification_limit = "clarification_limit"
    policy_dispute = "policy_dispute"
    prompt_injection = "prompt_injection"


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    customer_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    assignee_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"), index=True)

    subject: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)

    ticket_type: Mapped[TicketType] = mapped_column(
        Enum(TicketType, native_enum=False, length=20),
        default=TicketType.general,
        server_default=TicketType.general.value,
        index=True,
    )
    status: Mapped[TicketStatus] = mapped_column(
        Enum(TicketStatus, native_enum=False, length=30),
        default=TicketStatus.open,
        index=True,
    )
    priority: Mapped[TicketPriority] = mapped_column(
        Enum(TicketPriority, native_enum=False, length=20),
        default=TicketPriority.medium,
    )

    # human-in-the-loop handoff
    escalated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    escalation_reason: Mapped[EscalationReason | None] = mapped_column(
        Enum(EscalationReason, native_enum=False, length=30)
    )
    ai_summary: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
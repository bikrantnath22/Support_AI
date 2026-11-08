import enum
import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Enum, ForeignKey, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class FeedbackSource(str, enum.Enum):
    customer = "customer"
    staff = "staff"


class Rating(str, enum.Enum):
    good = "good"
    bad = "bad"


class FailureType(str, enum.Enum):
    wrong_answer = "wrong_answer"
    missing_info = "missing_info"
    bad_citation = "bad_citation"
    should_have_escalated = "should_have_escalated"
    unnecessary_escalation = "unnecessary_escalation"
    tone = "tone"
    other = "other"


class MessageFeedback(Base):
    __tablename__ = "message_feedback"
    __table_args__ = (
        UniqueConstraint("message_id", "user_id", name="uq_feedback_message_user"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    message_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE")
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    source: Mapped[FeedbackSource] = mapped_column(
        Enum(FeedbackSource, native_enum=False, length=20)
    )
    rating: Mapped[Rating] = mapped_column(Enum(Rating, native_enum=False, length=10))
    failure_type: Mapped[FailureType | None] = mapped_column(
        Enum(FailureType, native_enum=False, length=30)
    )
    corrected_answer: Mapped[str | None] = mapped_column(Text)
    comment: Mapped[str | None] = mapped_column(Text)
    used_in_golden_set: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.models.ticket import EscalationReason, TicketPriority, TicketStatus, TicketType
from app.models.ticket_event import ActorType, EventType


class TicketCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=10000)


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    customer_id: UUID
    assignee_id: UUID | None
    subject: str
    description: str
    ticket_type: TicketType = TicketType.general
    status: TicketStatus
    priority: TicketPriority
    created_at: datetime
    updated_at: datetime

class CommentCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    body: str = Field(min_length=1, max_length=10000)
    is_internal: bool = False


class CommentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    ticket_id: UUID
    author_id: UUID
    body: str
    is_internal: bool
    created_at: datetime

class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    event_type: EventType
    actor_type: ActorType
    actor_id: UUID | None
    from_value: str | None
    to_value: str | None
    note: str | None
    created_at: datetime


class StaffTicketDetail(BaseModel):
    """Staff-only full view. Never returned to customers."""

    id: UUID
    subject: str
    description: str
    ticket_type: TicketType = TicketType.general
    status: TicketStatus
    priority: TicketPriority
    customer_id: UUID
    customer_email: EmailStr
    customer_name: str | None
    assignee_id: UUID | None
    escalation_reason: EscalationReason | None
    ai_summary: str | None
    escalated_at: datetime | None
    created_at: datetime
    updated_at: datetime
    comments: list[CommentOut]
    events: list[EventOut]

class QueueItem(BaseModel):
    """Staff-only view of an escalated ticket. Never returned to customers."""

    id: UUID
    subject: str
    description: str
    ticket_type: TicketType = TicketType.general
    priority: TicketPriority
    customer_id: UUID
    customer_email: EmailStr
    customer_name: str | None
    escalation_reason: EscalationReason | None
    ai_summary: str | None
    escalated_at: datetime | None
    created_at: datetime

class AssignRequest(BaseModel):
    assignee_id: UUID

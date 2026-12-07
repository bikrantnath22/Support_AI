from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.roles import Role
from app.models.ticket import Ticket, TicketStatus
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User
from app.schemas.ticket import QueueItem
from app.services.tickets import InvalidTransition


class InvalidAssignee(Exception):
    """The chosen user is not an active staff member."""


async def list_escalation_queue(
    db: AsyncSession, limit: int = 20, offset: int = 0
) -> list[QueueItem]:
    """Tickets waiting for a human, longest-waiting first.

    The caller must be an admin; the route enforces that.
    """
    q = (
        select(Ticket, User.email, User.full_name)
        .join(User, User.id == Ticket.customer_id)
        .where(Ticket.status == TicketStatus.pending_assignment)
        .order_by(Ticket.escalated_at, Ticket.id)
        .limit(limit)
        .offset(offset)
    )
    rows = (await db.execute(q)).all()
    return [
        QueueItem(
            id=t.id,
            subject=t.subject,
            description=t.description,
            ticket_type=t.ticket_type,
            priority=t.priority,
            customer_id=t.customer_id,
            customer_email=email,
            customer_name=name,
            escalation_reason=t.escalation_reason,
            ai_summary=t.ai_summary,
            escalated_at=t.escalated_at,
            created_at=t.created_at,
        )
        for t, email, name in rows
    ]

async def assign_ticket(
    db: AsyncSession, admin: User, ticket_id: UUID, assignee_id: UUID
) -> Ticket | None:
    """Give an escalated ticket to a human staff member. The caller must be an admin.

    Returns None if the ticket doesn't exist.
    """
    # Lock the row: a second admin assigning the same ticket waits here, then sees the result.
    result = await db.execute(
        select(Ticket).where(Ticket.id == ticket_id).with_for_update()
    )
    ticket = result.scalar_one_or_none()
    if ticket is None:
        await db.rollback()
        return None

    if ticket.status != TicketStatus.pending_assignment:
        await db.rollback()
        raise InvalidTransition("Ticket is not waiting for assignment")

    assignee = await db.get(User, assignee_id)
    if assignee is None or assignee.role != Role.staff.value or not assignee.is_active:
        await db.rollback()
        raise InvalidAssignee("Assignee must be an active staff member")

    ticket.assignee_id = assignee.id
    ticket.status = TicketStatus.in_progress

    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.assigned,
            actor_type=ActorType.human,
            actor_id=admin.id,
            to_value=str(assignee.id),
        )
    )
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.status_changed,
            actor_type=ActorType.human,
            actor_id=admin.id,
            from_value=TicketStatus.pending_assignment.value,
            to_value=TicketStatus.in_progress.value,
        )
    )
    await db.commit()
    await db.refresh(ticket)
    return ticket


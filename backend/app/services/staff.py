from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.roles import Role
from app.models.pending_action import PendingAction, PendingActionStatus
from app.models.ticket import Ticket, TicketStatus
from app.models.ticket_comment import TicketComment
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User
from app.schemas.ticket import CommentOut, EventOut, StaffTicketDetail
from app.services.tickets import InvalidTransition, NotAllowed


async def get_staff_ticket_detail(db: AsyncSession, ticket_id: UUID) -> StaffTicketDetail | None:
    """Full ticket view. The caller must be staff or admin; the route enforces that."""
    row = (
        await db.execute(
            select(Ticket, User.email, User.full_name)
            .join(User, User.id == Ticket.customer_id)
            .where(Ticket.id == ticket_id)
        )
    ).one_or_none()
    if row is None:
        return None
    ticket, email, name = row

    comments = (
        await db.execute(
            select(TicketComment)
            .where(TicketComment.ticket_id == ticket.id)
            .order_by(TicketComment.created_at, TicketComment.id)
        )
    ).scalars().all()
    events = (
        await db.execute(
            select(TicketEvent)
            .where(TicketEvent.ticket_id == ticket.id)
            .order_by(TicketEvent.created_at, TicketEvent.id)
        )
    ).scalars().all()

    return StaffTicketDetail(
        id=ticket.id,
        subject=ticket.subject,
        description=ticket.description,
        ticket_type=ticket.ticket_type,
        status=ticket.status,
        priority=ticket.priority,
        customer_id=ticket.customer_id,
        customer_email=email,
        customer_name=name,
        assignee_id=ticket.assignee_id,
        escalation_reason=ticket.escalation_reason,
        ai_summary=ticket.ai_summary,
        escalated_at=ticket.escalated_at,
        created_at=ticket.created_at,
        updated_at=ticket.updated_at,
        comments=[CommentOut.model_validate(c) for c in comments],
        events=[EventOut.model_validate(e) for e in events],
    )


async def resolve_ticket(db: AsyncSession, user: User, ticket_id: UUID) -> Ticket | None:
    """Mark a ticket resolved. Only its assignee or an admin may do this.

    Returns None if the ticket doesn't exist.
    """
    result = await db.execute(select(Ticket).where(Ticket.id == ticket_id).with_for_update())
    ticket = result.scalar_one_or_none()
    if ticket is None:
        await db.rollback()
        return None

    if user.role != Role.admin.value and ticket.assignee_id != user.id:
        await db.rollback()
        raise NotAllowed("Only the assignee or an admin can resolve this ticket")
    if ticket.status not in (TicketStatus.in_progress, TicketStatus.waiting_customer):
        await db.rollback()
        raise InvalidTransition("Ticket is not being worked on")

    open_action = (
        await db.execute(
            select(PendingAction).where(
                PendingAction.ticket_id == ticket.id,
                PendingAction.status == PendingActionStatus.pending,
            )
        )
    ).scalar_one_or_none()
    if open_action is not None:
        await db.rollback()
        raise InvalidTransition(
            "Approve or reject the pending order action before resolving this ticket."
        )

    previous = ticket.status
    ticket.status = TicketStatus.resolved
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.status_changed,
            actor_type=ActorType.human,
            actor_id=user.id,
            from_value=previous.value,
            to_value=TicketStatus.resolved.value,
        )
    )
    await db.commit()
    await db.refresh(ticket)
    return ticket
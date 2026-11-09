import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.roles import STAFF_ROLES
from app.models.ticket import Ticket, TicketStatus
from app.models.ticket_comment import TicketComment
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User
from app.schemas.ticket import CommentCreate, TicketCreate

class NotAllowed(Exception):
    """The user may see the ticket but may not perform this action."""


class TicketClosed(Exception):
    """The ticket is closed and only staff may still add to it."""

def is_staff(user: User) -> bool:
    return user.role in STAFF_ROLES


async def create_ticket(db: AsyncSession, customer: User, data: TicketCreate) -> Ticket:
    ticket = Ticket(
        customer_id=customer.id,
        subject=data.subject,
        description=data.description,
    )
    db.add(ticket)
    await db.flush()  # assigns ticket.id so the event can reference it

    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.created,
            actor_type=ActorType.human,
            actor_id=customer.id,
            to_value=TicketStatus.open.value,
        )
    )
    await db.commit()
    await db.refresh(ticket)
    return ticket


async def list_tickets(
    db: AsyncSession,
    user: User,
    status: TicketStatus | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Ticket]:
    q = (
        select(Ticket)
        .order_by(Ticket.created_at.desc(), Ticket.id)
        .limit(limit)
        .offset(offset)
    )
    if not is_staff(user):
        q = q.where(Ticket.customer_id == user.id)
    if status is not None:
        q = q.where(Ticket.status == status)
    result = await db.execute(q)
    return list(result.scalars().all())


async def get_ticket_for_user(
    db: AsyncSession, user: User, ticket_id: uuid.UUID
) -> Ticket | None:
    """Returns the ticket, or None if it doesn't exist or the user may not see it."""
    ticket = await db.get(Ticket, ticket_id)
    if ticket is None:
        return None
    if not is_staff(user) and ticket.customer_id != user.id:
        return None
    return ticket

async def add_comment(
    db: AsyncSession, user: User, ticket_id: uuid.UUID, data: CommentCreate
) -> TicketComment | None:
    """Returns None if the ticket doesn't exist or isn't visible to the user."""
    ticket = await get_ticket_for_user(db, user, ticket_id)
    if ticket is None:
        return None
    if data.is_internal and not is_staff(user):
        raise NotAllowed("Only staff can add internal notes")
    if ticket.status == TicketStatus.closed and not is_staff(user):
        raise TicketClosed()

    comment = TicketComment(
        ticket_id=ticket.id,
        author_id=user.id,
        body=data.body,
        is_internal=data.is_internal,
    )
    db.add(comment)
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.comment_added,
            actor_type=ActorType.human,
            actor_id=user.id,
            to_value="internal" if data.is_internal else "public",
        )
    )
    await db.commit()
    await db.refresh(comment)
    return comment


async def list_comments(
    db: AsyncSession, user: User, ticket_id: uuid.UUID
) -> list[TicketComment] | None:
    """Returns None if the ticket doesn't exist or isn't visible to the user."""
    ticket = await get_ticket_for_user(db, user, ticket_id)
    if ticket is None:
        return None

    q = (
        select(TicketComment)
        .where(TicketComment.ticket_id == ticket.id)
        .order_by(TicketComment.created_at, TicketComment.id)
    )
    if not is_staff(user):
        q = q.where(TicketComment.is_internal.is_(False))
    result = await db.execute(q)
    return list(result.scalars().all())
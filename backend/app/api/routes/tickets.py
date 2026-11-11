from uuid import UUID
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.ticket import EscalationReason, TicketStatus
from app.models.user import User
from app.schemas.ticket import TicketCreate, TicketOut
from app.services import tickets as ticket_service
from app.schemas.ticket import CommentCreate, CommentOut, TicketCreate, TicketOut

router = APIRouter(prefix="/api/tickets", tags=["tickets"])


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
async def create_ticket(
    body: TicketCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ticket_service.create_ticket(db, user, body)


@router.get("", response_model=list[TicketOut])
async def list_tickets(
    status_filter: TicketStatus | None = Query(None, alias="status"),
    assignee: Literal["me"] | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await ticket_service.list_tickets(
        db, user, status_filter, limit, offset, assigned_to_me=(assignee == "me")
    )

@router.get("/{ticket_id}", response_model=TicketOut)
async def get_ticket(
    ticket_id: UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    ticket = await ticket_service.get_ticket_for_user(db, user, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket

@router.post(
    "/{ticket_id}/comments",
    response_model=CommentOut,
    status_code=status.HTTP_201_CREATED,
)
async def add_comment(
    ticket_id: UUID,
    body: CommentCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        comment = await ticket_service.add_comment(db, user, ticket_id, body)
    except ticket_service.NotAllowed as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except ticket_service.TicketClosed:
        raise HTTPException(status.HTTP_409_CONFLICT, "Ticket is closed")
    if comment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return comment


@router.get("/{ticket_id}/comments", response_model=list[CommentOut])
async def list_comments(
    ticket_id: UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    comments = await ticket_service.list_comments(db, user, ticket_id)
    if comments is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return comments

@router.post("/{ticket_id}/escalate", response_model=TicketOut)
async def escalate_ticket(
    ticket_id: UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        ticket = await ticket_service.escalate_ticket(
            db, user, ticket_id, EscalationReason.user_requested
        )
    except ticket_service.InvalidTransition as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket
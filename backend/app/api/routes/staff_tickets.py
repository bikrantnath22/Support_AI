from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_staff
from app.db.session import get_db
from app.models.user import User
from app.schemas.ticket import StaffTicketDetail, TicketOut
from app.services import staff as staff_service
from app.services import tickets as ticket_service

router = APIRouter(prefix="/api/staff", tags=["staff"])


@router.get("/tickets/{ticket_id}", response_model=StaffTicketDetail)
async def staff_ticket_detail(
    ticket_id: UUID,
    staff: User = Depends(require_staff),
    db: AsyncSession = Depends(get_db),
):
    detail = await staff_service.get_staff_ticket_detail(db, ticket_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return detail


@router.post("/tickets/{ticket_id}/resolve", response_model=TicketOut)
async def resolve_ticket(
    ticket_id: UUID,
    staff: User = Depends(require_staff),
    db: AsyncSession = Depends(get_db),
):
    try:
        ticket = await staff_service.resolve_ticket(db, staff, ticket_id)
    except ticket_service.NotAllowed as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except ticket_service.InvalidTransition as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket
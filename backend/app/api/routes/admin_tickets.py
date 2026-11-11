from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.db.session import get_db
from app.models.user import User
from app.schemas.ticket import AssignRequest, QueueItem, TicketOut
from app.services import assignment as assignment_service
from app.services import tickets as ticket_service

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/queue", response_model=list[QueueItem])
async def escalation_queue(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    return await assignment_service.list_escalation_queue(db, limit, offset)


@router.post("/tickets/{ticket_id}/assign", response_model=TicketOut)
async def assign_ticket(
    ticket_id: UUID,
    body: AssignRequest,
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    try:
        ticket = await assignment_service.assign_ticket(
            db, admin, ticket_id, body.assignee_id
        )
    except ticket_service.InvalidTransition as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    except assignment_service.InvalidAssignee as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(e))
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    return ticket
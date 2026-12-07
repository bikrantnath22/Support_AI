"""Customer order API endpoints."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_roles
from app.core.roles import Role
from app.db.session import get_db
from app.models.user import User
from app.schemas.order import CustomerOrderOut
from app.services import orders as order_service

router = APIRouter(prefix="/api/orders", tags=["orders"])


@router.get("", response_model=list[CustomerOrderOut])
async def list_my_orders(
    limit: int = Query(50, ge=1, le=100),
    user: User = Depends(require_roles(Role.customer.value)),
    db: AsyncSession = Depends(get_db),
) -> list[CustomerOrderOut]:
    """Return orders belonging to the signed-in customer."""
    return await order_service.list_customer_orders(db, user, limit=limit)

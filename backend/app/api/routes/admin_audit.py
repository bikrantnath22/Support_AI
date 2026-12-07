"""Admin-only endpoints for append-only audit logs and active refund policies."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.core.config import settings
from app.db.session import get_db
from app.models.audit_log import AuditLog
from app.models.refund_policy import RefundPolicy
from app.models.user import User
from app.schemas.pending_action import AuditLogOut, RefundPolicyOut

router = APIRouter(prefix="/api/admin", tags=["admin audit"])


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@router.get("/audit-logs", response_model=list[AuditLogOut])
async def list_audit_logs(
    entity_type: str | None = Query(None),
    entity_id: str | None = Query(None),
    actor_user_id: UUID | None = Query(None),
    actor_role: str | None = Query(None),
    action: str | None = Query(None),
    start_at: datetime | None = Query(None),
    end_at: datetime | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> list[AuditLogOut]:
    """Read audit log entries with entity, actor, action, and date filters."""
    utc_start = _utc(start_at)
    utc_end = _utc(end_at)
    if utc_start is not None and utc_end is not None and utc_start > utc_end:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "start_at must be earlier than end_at",
        )

    stmt = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
    if entity_type:
        stmt = stmt.where(AuditLog.entity_type == entity_type.strip())
    if entity_id:
        stmt = stmt.where(AuditLog.entity_id == entity_id.strip())
    if actor_user_id is not None:
        stmt = stmt.where(AuditLog.actor_user_id == actor_user_id)
    if actor_role:
        stmt = stmt.where(AuditLog.actor_role == actor_role.strip())
    if action:
        stmt = stmt.where(AuditLog.action == action.strip())
    if utc_start is not None:
        stmt = stmt.where(AuditLog.created_at >= utc_start)
    if utc_end is not None:
        stmt = stmt.where(AuditLog.created_at <= utc_end)

    stmt = stmt.limit(limit).offset(offset)
    rows = list((await db.execute(stmt)).scalars().all())
    return [AuditLogOut.model_validate(row) for row in rows]


@router.get("/refund-policies", response_model=list[RefundPolicyOut])
async def list_refund_policies(
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
) -> list[RefundPolicyOut]:
    """List refund and cancellation policies alongside active config limits."""
    rows = list(
        (
            await db.execute(
                select(RefundPolicy).order_by(RefundPolicy.is_active.desc(), RefundPolicy.name.asc())
            )
        ).scalars().all()
    )
    return [
        RefundPolicyOut(
            id=row.id,
            name=row.name,
            refund_window_days=row.refund_window_days,
            staff_approval_limit=row.staff_approval_limit,
            allow_refund_statuses=list(row.allow_refund_statuses),
            allow_cancel_statuses=list(row.allow_cancel_statuses),
            is_active=row.is_active,
            effective_staff_approval_limit=settings.STAFF_APPROVAL_LIMIT,
            currency=settings.SHOP_CURRENCY,
        )
        for row in rows
    ]

"""Pending write-action listing, approval, and rejection endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, require_roles, require_staff
from app.core.roles import Role
from app.db.session import get_db
from app.models.pending_action import PendingActionStatus
from app.models.user import User
from app.schemas.pending_action import ActionDecisionRequest, PendingActionOut
from app.services import pending_actions as pending_service

router = APIRouter(prefix="/api", tags=["pending actions"])


@router.get("/staff/pending-actions", response_model=list[PendingActionOut])
async def list_staff_pending_actions(
    status_filter: PendingActionStatus | None = Query(None, alias="status"),
    ticket_id: UUID | None = Query(None),
    limit: int = Query(100, ge=1, le=200),
    actor: User = Depends(require_staff),
    db: AsyncSession = Depends(get_db),
) -> list[PendingActionOut]:
    """List pending actions assigned to current staff member, or all actions for admin."""
    return await pending_service.list_pending_actions(
        db,
        actor,
        status_filter=status_filter,
        ticket_id=ticket_id,
        limit=limit,
    )


@router.get("/pending-actions/my", response_model=list[PendingActionOut])
async def list_my_pending_actions(
    ticket_id: UUID | None = Query(None),
    user: User = Depends(require_roles(Role.customer.value)),
    db: AsyncSession = Depends(get_db),
) -> list[PendingActionOut]:
    """List write-action statuses belonging to the signed-in customer."""
    return await pending_service.list_customer_ticket_actions(
        db,
        user,
        ticket_id=ticket_id,
    )


async def _handle_decision(
    *,
    action_id: UUID,
    decision_kind: str,
    decision_note: str | None,
    actor: User,
    db: AsyncSession,
) -> PendingActionOut:
    try:
        return await pending_service.decide_pending_action(
            db,
            actor=actor,
            action_id=action_id,
            decision_kind=decision_kind,  # type: ignore[arg-type]
            decision_note=decision_note,
        )
    except pending_service.PendingActionNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except (pending_service.PendingActionForbidden, pending_service.ApprovalLimitExceeded) as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except pending_service.InvalidActionDecision as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except (pending_service.ActionAlreadyDecided, pending_service.ExecutionEligibilityFailed) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.post("/pending-actions/{action_id}/recommend", response_model=PendingActionOut)
async def recommend_pending_action(
    action_id: UUID,
    body: ActionDecisionRequest | None = None,
    actor: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PendingActionOut:
    """Record assigned staff pre-approval on a high-value action for final Admin execution."""
    try:
        return await pending_service.recommend_pending_action(
            db,
            actor=actor,
            action_id=action_id,
            decision_note=body.decision_note if body is not None else None,
        )
    except pending_service.PendingActionNotFound as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except pending_service.PendingActionForbidden as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except pending_service.ActionAlreadyDecided as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@router.post("/pending-actions/{action_id}/approve", response_model=PendingActionOut)
async def approve_pending_action(
    action_id: UUID,
    body: ActionDecisionRequest | None = None,
    actor: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PendingActionOut:
    """Approve and atomically execute a pending refund or cancellation action."""
    return await _handle_decision(
        action_id=action_id,
        decision_kind="approve",
        decision_note=body.decision_note if body is not None else None,
        actor=actor,
        db=db,
    )


@router.post("/pending-actions/{action_id}/reject", response_model=PendingActionOut)
async def reject_pending_action(
    action_id: UUID,
    body: ActionDecisionRequest,
    actor: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> PendingActionOut:
    """Reject a pending refund or cancellation action with a required reason."""
    return await _handle_decision(
        action_id=action_id,
        decision_kind="reject",
        decision_note=body.decision_note,
        actor=actor,
        db=db,
    )

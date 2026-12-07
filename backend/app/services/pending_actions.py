"""Service layer for ticket-backed pending write actions, approvals, and atomic execution."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.roles import Role
from app.models.customer import Customer
from app.models.order import Order, OrderItem, OrderStatus
from app.models.pending_action import (
    PendingAction,
    PendingActionStatus,
    PendingActionType,
)
from app.models.refund import Refund, RefundStatus
from app.models.shipment import Shipment, ShipmentStatus
from app.models.ticket import (
    EscalationReason,
    Ticket,
    TicketPriority,
    TicketStatus,
    TicketType,
)
from app.models.ticket_comment import TicketComment
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User
from app.schemas.pending_action import PendingActionOut
from app.services import orders as order_service
from app.services.audit import record_audit_async
from app.services.eligibility import (
    ActionKind,
    EligibilityDecision,
    evaluate_action_eligibility,
)
from app.services.idempotency import acquire_idempotency_lock, derive_idempotency_key

logger = logging.getLogger(__name__)


class PendingActionNotFound(Exception):
    pass


class PendingActionForbidden(Exception):
    pass


class ApprovalLimitExceeded(Exception):
    pass


class ActionAlreadyDecided(Exception):
    pass


class InvalidActionDecision(Exception):
    pass


class ExecutionEligibilityFailed(Exception):
    def __init__(self, message: str, *, action: PendingAction):
        super().__init__(message)
        self.action = action


@dataclass(frozen=True)
class WriteActionRequestResult:
    status: Literal["pending_staff_approval", "ineligible", "refused"]
    message: str
    reason_code: str
    order_id: uuid.UUID | None = None
    order_number: str | None = None
    pending_action_id: uuid.UUID | None = None
    ticket_id: uuid.UUID | None = None
    requires_approval_level: Literal["staff", "admin"] | None = None
    idempotency_key: str | None = None
    idempotent_replay: bool = False


def _role_value(user: User) -> str:
    return getattr(user.role, "value", str(user.role))


def _format_customer_notification(
    *,
    action_type: PendingActionType,
    order_number: str,
    outcome: Literal["executed", "rejected", "failed"],
    decision_note: str | None = None,
    reason_message: str | None = None,
) -> str:
    label = "refund" if action_type == PendingActionType.refund else "cancellation"
    if outcome == "executed":
        base = f"Your {label} request for order {order_number} has been approved and processed."
        return f"{base}\nNote: {decision_note}" if decision_note else base
    if outcome == "rejected":
        base = f"Your {label} request for order {order_number} was declined by support."
        return f"{base}\nReason: {decision_note}" if decision_note else base
    return (
        f"Your {label} request for order {order_number} could not be completed: "
        f"{reason_message or 'order eligibility changed prior to execution'}."
    )


def _close_ticket_with_notification(
    db: AsyncSession,
    *,
    ticket: Ticket,
    actor: User,
    notification_body: str,
) -> None:
    previous_status = ticket.status
    ticket.status = TicketStatus.closed
    db.add(
        TicketComment(
            ticket_id=ticket.id,
            author_id=actor.id,
            body=notification_body,
            is_internal=False,
        )
    )
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.comment_added,
            actor_type=ActorType.human,
            actor_id=actor.id,
            to_value="public",
        )
    )
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.status_changed,
            actor_type=ActorType.human,
            actor_id=actor.id,
            from_value=previous_status.value,
            to_value=TicketStatus.closed.value,
        )
    )


async def request_write_action(
    db: AsyncSession,
    *,
    auth_user: User,
    order_ref: str,
    action_type: ActionKind,
    reason: str | None = None,
    request_id: str | None = None,
    explicit_idempotency_key: str | None = None,
    redis: Redis | None = None,
) -> WriteActionRequestResult:
    """Validate ownership + policy + idempotency and create a ticketed pending action."""
    actor_role = _role_value(auth_user)
    resolved = await order_service.resolve_customer_order(db, auth_user, order_ref)
    if isinstance(resolved, order_service.OrderLookupFailure):
        return WriteActionRequestResult(
            status="refused",
            message=resolved.message,
            reason_code=resolved.reason_code,
        )

    order = resolved
    customer = await order_service.get_customer_profile(db, auth_user)
    if customer is None:
        return WriteActionRequestResult(
            status="refused",
            message="No customer profile is linked to your account.",
            reason_code="customer_profile_missing",
        )

    if explicit_idempotency_key:
        tampered = (
            await db.execute(
                select(PendingAction).where(
                    PendingAction.idempotency_key == explicit_idempotency_key
                )
            )
        ).scalar_one_or_none()
        if tampered is not None and (
            tampered.customer_id != customer.id
            or tampered.order_id != order.id
            or tampered.action_type.value != action_type
        ):
            await record_audit_async(
                db,
                actor_user_id=auth_user.id,
                actor_role=actor_role,
                action="tampered_idempotency_key",
                entity_type="pending_action",
                entity_id=str(tampered.id),
                payload={
                    "attempted_key": explicit_idempotency_key,
                    "attempted_order_id": str(order.id),
                    "attempted_action": action_type,
                },
                commit=True,
            )
            return WriteActionRequestResult(
                status="refused",
                message="Invalid idempotency key for this customer order request.",
                reason_code="tampered_idempotency_key",
            )
        idempotency_key = explicit_idempotency_key
    else:
        idempotency_key = derive_idempotency_key(
            customer_id=customer.id,
            order_id=order.id,
            action_type=action_type,
            client_request_id=request_id,
        )

    async with acquire_idempotency_lock(redis, idempotency_key):
        existing = (
            await db.execute(
                select(PendingAction).where(
                    PendingAction.idempotency_key == idempotency_key
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            level: Literal["staff", "admin"] = (
                "admin"
                if (existing.amount or Decimal("0.00")) > settings.STAFF_APPROVAL_LIMIT
                else "staff"
            )
            return WriteActionRequestResult(
                status="pending_staff_approval",
                message=(
                    f"A {action_type} request for order {order.order_number} is already "
                    f"pending staff approval (ticket {existing.ticket_id})."
                ),
                reason_code="idempotent_replay",
                order_id=order.id,
                order_number=order.order_number,
                pending_action_id=existing.id,
                ticket_id=existing.ticket_id,
                requires_approval_level=level,
                idempotency_key=idempotency_key,
                idempotent_replay=True,
            )

        _, _, has_refund, _ = await order_service.load_order_context(db, order)
        policy = await order_service.get_active_refund_policy(db)
        decision = evaluate_action_eligibility(
            order,
            policy,
            action_type=action_type,
            has_completed_refund=has_refund,
        )
        await record_audit_async(
            db,
            actor_user_id=auth_user.id,
            actor_role=actor_role,
            action="action_eligibility_evaluated",
            entity_type="order",
            entity_id=str(order.id),
            payload={
                "order_number": order.order_number,
                "action_type": action_type,
                "eligible": decision.eligible,
                "reason_code": decision.reason_code,
                "requires_approval_level": decision.requires_approval_level,
            },
        )

        if not decision.eligible:
            await record_audit_async(
                db,
                actor_user_id=auth_user.id,
                actor_role=actor_role,
                action="write_action_ineligible",
                entity_type="order",
                entity_id=str(order.id),
                payload={
                    "order_number": order.order_number,
                    "action_type": action_type,
                    "reason_code": decision.reason_code,
                },
                commit=True,
            )
            return WriteActionRequestResult(
                status="ineligible",
                message=decision.reason_message,
                reason_code=decision.reason_code,
                order_id=order.id,
                order_number=order.order_number,
            )

        clean_reason = (reason or "").strip()[:500] or f"Customer requested {action_type}"
        action_enum = PendingActionType(action_type)
        order_id = order.id
        order_number = order.order_number
        amount = order.total_amount
        needs_admin = amount > settings.STAFF_APPROVAL_LIMIT
        approval_level: Literal["staff", "admin"] = "admin" if needs_admin else "staff"

        ticket = Ticket(
            customer_id=auth_user.id,
            ticket_type=TicketType.action_request,
            status=TicketStatus.pending_assignment,
            priority=TicketPriority.high if needs_admin else TicketPriority.medium,
            subject=f"{action_type.title()} request for {order_number}",
            description=(
                f"Order {order_number} ({order.currency} {amount})\n"
                f"Requested action: {action_type}\n"
                f"Customer reason: {clean_reason}"
            ),
            escalated_at=datetime.now(UTC),
            escalation_reason=EscalationReason.user_requested,
            ai_summary=(
                f"Eligible {action_type} request for {order_number} "
                f"({order.currency} {amount}). Requires {approval_level} approval."
            ),
        )
        db.add(ticket)
        await db.flush()
        ticket_id = ticket.id

        db.add_all(
            [
                TicketEvent(
                    ticket_id=ticket_id,
                    event_type=EventType.created,
                    actor_type=ActorType.ai,
                    actor_id=None,
                    to_value=TicketStatus.open.value,
                ),
                TicketEvent(
                    ticket_id=ticket_id,
                    event_type=EventType.escalated,
                    actor_type=ActorType.ai,
                    actor_id=None,
                    from_value=TicketStatus.open.value,
                    to_value=TicketStatus.pending_assignment.value,
                    note=f"action_request:{action_type}",
                ),
            ]
        )

        pending = PendingAction(
            ticket_id=ticket_id,
            customer_id=customer.id,
            order_id=order_id,
            action_type=action_enum,
            amount=amount,
            status=PendingActionStatus.pending,
            idempotency_key=idempotency_key,
            requested_by=auth_user.id,
            result={
                "order_number": order_number,
                "reason": clean_reason,
                "requires_approval_level": approval_level,
                "eligibility_reason_code": decision.reason_code,
            },
        )
        try:
            db.add(pending)
            await db.flush()
            pending_id = pending.id

            await record_audit_async(
                db,
                actor_user_id=auth_user.id,
                actor_role=actor_role,
                action="pending_action_requested",
                entity_type="pending_action",
                entity_id=str(pending_id),
                payload={
                    "ticket_id": str(ticket_id),
                    "order_id": str(order_id),
                    "order_number": order_number,
                    "action_type": action_type,
                    "amount": str(amount),
                    "requires_approval_level": approval_level,
                    "idempotency_key": idempotency_key,
                },
            )
            await db.commit()
        except IntegrityError:
            await db.rollback()
            concurrent = (
                await db.execute(
                    select(PendingAction).where(
                        PendingAction.idempotency_key == idempotency_key
                    )
                )
            ).scalar_one()
            return WriteActionRequestResult(
                status="pending_staff_approval",
                message=(
                    f"Your {action_type} request for {order_number} is pending staff "
                    f"approval under ticket {concurrent.ticket_id}."
                ),
                reason_code="idempotent_replay",
                order_id=order_id,
                order_number=order_number,
                pending_action_id=concurrent.id,
                ticket_id=concurrent.ticket_id,
                requires_approval_level=approval_level,
                idempotency_key=idempotency_key,
                idempotent_replay=True,
            )

        return WriteActionRequestResult(
            status="pending_staff_approval",
            message=(
                f"Submitted {action_type} request for order {order_number}. "
                f"It is pending {approval_level} approval under ticket {ticket_id}."
            ),
            reason_code="pending_staff_approval",
            order_id=order_id,
            order_number=order_number,
            pending_action_id=pending_id,
            ticket_id=ticket_id,
            requires_approval_level=approval_level,
            idempotency_key=idempotency_key,
            idempotent_replay=False,
        )


async def _hydrate_pending_actions(
    db: AsyncSession,
    actions: list[PendingAction],
) -> list[PendingActionOut]:
    if not actions:
        return []

    order_ids = list({a.order_id for a in actions})
    ticket_ids = list({a.ticket_id for a in actions})
    customer_ids = list({a.customer_id for a in actions})

    orders_map = {
        o.id: o
        for o in (await db.execute(select(Order).where(Order.id.in_(order_ids)))).scalars().all()
    }
    tickets_map = {
        t.id: t
        for t in (await db.execute(select(Ticket).where(Ticket.id.in_(ticket_ids)))).scalars().all()
    }
    customers_map = {
        c.id: c
        for c in (
            await db.execute(select(Customer).where(Customer.id.in_(customer_ids)))
        ).scalars().all()
    }
    items_by_order: dict[uuid.UUID, list[OrderItem]] = {}
    for item in (
        await db.execute(select(OrderItem).where(OrderItem.order_id.in_(order_ids)))
    ).scalars().all():
        items_by_order.setdefault(item.order_id, []).append(item)

    refunded_orders = set(
        (
            await db.execute(
                select(Refund.order_id).where(
                    Refund.order_id.in_(order_ids),
                    Refund.status == RefundStatus.completed,
                )
            )
        ).scalars().all()
    )
    policy = await order_service.get_active_refund_policy(db)

    output: list[PendingActionOut] = []
    for act in actions:
        order = orders_map[act.order_id]
        ticket = tickets_map[act.ticket_id]
        cust = customers_map[act.customer_id]
        action_kind: ActionKind = (
            "refund" if act.action_type == PendingActionType.refund else "cancel"
        )
        decision: EligibilityDecision = evaluate_action_eligibility(
            order,
            policy,
            action_type=action_kind,
            has_completed_refund=order.id in refunded_orders,
        )
        effective_amount = act.amount if act.amount is not None else order.total_amount
        req_level = (
            "admin" if effective_amount > settings.STAFF_APPROVAL_LIMIT else "staff"
        )
        items_summary = ", ".join(
            f"{i.product_name} × {i.quantity}" for i in items_by_order.get(order.id, [])
        )
        res_meta = act.result or {}
        output.append(
            PendingActionOut(
                id=act.id,
                ticket_id=act.ticket_id,
                customer_id=act.customer_id,
                order_id=act.order_id,
                action_type=act.action_type,
                amount=act.amount,
                status=act.status,
                idempotency_key=act.idempotency_key,
                requested_by=act.requested_by,
                decided_by=act.decided_by,
                decided_at=act.decided_at,
                decision_note=act.decision_note,
                result=act.result,
                created_at=act.created_at,
                order_number=order.order_number,
                order_status=order.status.value,
                order_currency=order.currency,
                order_items_summary=items_summary or "Order items",
                customer_email=cust.email,
                customer_name=cust.full_name,
                ticket_subject=ticket.subject,
                ticket_status=ticket.status.value,
                assignee_id=ticket.assignee_id,
                eligibility_eligible=decision.eligible,
                eligibility_reason_code=decision.reason_code,
                eligibility_reason_message=decision.reason_message,
                requires_approval_level=req_level,
                staff_recommended=bool(res_meta.get("staff_recommended", False)),
                staff_recommended_by=(
                    str(res_meta["staff_recommended_by"])
                    if res_meta.get("staff_recommended_by")
                    else None
                ),
                staff_recommended_at=(
                    str(res_meta["staff_recommended_at"])
                    if res_meta.get("staff_recommended_at")
                    else None
                ),
                staff_recommendation_note=(
                    str(res_meta["staff_recommendation_note"])
                    if res_meta.get("staff_recommendation_note")
                    else None
                ),
            )
        )
    return output


async def list_pending_actions(
    db: AsyncSession,
    actor: User,
    *,
    status_filter: PendingActionStatus | None = None,
    ticket_id: uuid.UUID | None = None,
    limit: int = 100,
) -> list[PendingActionOut]:
    """List pending actions scoped to assignee for staff, or all for admin."""
    role = _role_value(actor)
    q = (
        select(PendingAction)
        .join(Ticket, Ticket.id == PendingAction.ticket_id)
        .order_by(PendingAction.created_at.desc())
        .limit(limit)
    )
    if role == Role.staff.value:
        q = q.where(Ticket.assignee_id == actor.id)
    elif role != Role.admin.value:
        raise PendingActionForbidden("Only staff or admins can view pending actions.")

    if status_filter is not None:
        q = q.where(PendingAction.status == status_filter)
    if ticket_id is not None:
        q = q.where(PendingAction.ticket_id == ticket_id)

    rows = list((await db.execute(q)).scalars().all())
    return await _hydrate_pending_actions(db, rows)


async def list_customer_ticket_actions(
    db: AsyncSession,
    customer_user: User,
    *,
    ticket_id: uuid.UUID | None = None,
) -> list[PendingActionOut]:
    """List pending actions owned strictly by the authenticated customer."""
    customer = await order_service.get_customer_profile(db, customer_user)
    if customer is None:
        return []
    q = (
        select(PendingAction)
        .where(PendingAction.customer_id == customer.id)
        .order_by(PendingAction.created_at.desc())
    )
    if ticket_id is not None:
        q = q.where(PendingAction.ticket_id == ticket_id)
    rows = list((await db.execute(q)).scalars().all())
    return await _hydrate_pending_actions(db, rows)


async def recommend_pending_action(
    db: AsyncSession,
    *,
    actor: User,
    action_id: uuid.UUID,
    decision_note: str | None = None,
) -> PendingActionOut:
    """Record assigned staff pre-approval on a high-value pending action for Admin review."""
    actor_role = _role_value(actor)
    if actor_role != Role.staff.value:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="unauthorized_action_decision_role",
            entity_type="pending_action",
            entity_id=str(action_id),
            payload={"decision": "recommend"},
            commit=True,
        )
        raise PendingActionForbidden("Only assigned staff can forward actions for Admin approval.")

    clean_note = (decision_note or "").strip() or None
    action = (
        await db.execute(
            select(PendingAction)
            .where(PendingAction.id == action_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if action is None:
        raise PendingActionNotFound("Pending action not found.")

    ticket = (
        await db.execute(
            select(Ticket).where(Ticket.id == action.ticket_id).with_for_update()
        )
    ).scalar_one()
    order = (
        await db.execute(
            select(Order).where(Order.id == action.order_id)
        )
    ).scalar_one()

    if ticket.assignee_id != actor.id:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="unauthorized_action_approval_attempt",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={
                "ticket_id": str(ticket.id),
                "assignee_id": str(ticket.assignee_id) if ticket.assignee_id else None,
                "decision": "recommend",
            },
            commit=True,
        )
        raise PendingActionForbidden("You can only forward tickets assigned to you.")

    if action.status != PendingActionStatus.pending:
        raise ActionAlreadyDecided(
            f"Pending action has already been decided (status: {action.status.value})."
        )

    now = datetime.now(UTC)
    recommender_name = (actor.full_name or "").strip() or actor.email
    action.result = {
        **(action.result or {}),
        "staff_recommended": True,
        "staff_recommended_by_id": str(actor.id),
        "staff_recommended_by": recommender_name,
        "staff_recommended_at": now.isoformat(),
        "staff_recommendation_note": clean_note,
    }

    internal_msg = f"Staff pre-approved by {recommender_name} — forwarded for Admin final approval."
    if clean_note:
        internal_msg = f"{internal_msg}\nNote: {clean_note}"

    db.add(
        TicketComment(
            ticket_id=ticket.id,
            author_id=actor.id,
            body=internal_msg,
            is_internal=True,
        )
    )
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            event_type=EventType.comment_added,
            actor_type=ActorType.human,
            actor_id=actor.id,
            to_value="internal",
        )
    )
    await record_audit_async(
        db,
        actor_user_id=actor.id,
        actor_role=actor_role,
        action="pending_action_staff_recommended",
        entity_type="pending_action",
        entity_id=str(action.id),
        payload={
            "ticket_id": str(ticket.id),
            "order_id": str(order.id),
            "order_number": order.order_number,
            "note": clean_note,
        },
    )
    await db.commit()
    hydrated = await _hydrate_pending_actions(db, [action])
    return hydrated[0]


async def decide_pending_action(
    db: AsyncSession,
    *,
    actor: User,
    action_id: uuid.UUID,
    decision_kind: Literal["approve", "reject"],
    decision_note: str | None = None,
) -> PendingActionOut:
    """Approve (with atomic execution) or reject a pending action under strict RBAC & limits."""
    actor_role = _role_value(actor)
    if actor_role not in {Role.staff.value, Role.admin.value}:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="unauthorized_action_decision_role",
            entity_type="pending_action",
            entity_id=str(action_id),
            payload={"decision": decision_kind},
            commit=True,
        )
        raise PendingActionForbidden("Only staff or admins can decide pending actions.")

    clean_note = (decision_note or "").strip() or None
    if decision_kind == "reject" and not clean_note:
        raise InvalidActionDecision("A decision_note is required when rejecting an action.")

    action = (
        await db.execute(
            select(PendingAction)
            .where(PendingAction.id == action_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if action is None:
        raise PendingActionNotFound("Pending action not found.")

    ticket = (
        await db.execute(
            select(Ticket).where(Ticket.id == action.ticket_id).with_for_update()
        )
    ).scalar_one()
    order = (
        await db.execute(
            select(Order).where(Order.id == action.order_id).with_for_update()
        )
    ).scalar_one()

    # Staff may only decide actions on tickets explicitly assigned to them.
    if actor_role == Role.staff.value and ticket.assignee_id != actor.id:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="unauthorized_action_approval_attempt",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={
                "ticket_id": str(ticket.id),
                "assignee_id": str(ticket.assignee_id) if ticket.assignee_id else None,
                "decision": decision_kind,
            },
            commit=True,
        )
        raise PendingActionForbidden("You can only act on tickets assigned to you.")

    if action.status != PendingActionStatus.pending:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="duplicate_action_decision_blocked",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={"current_status": action.status.value, "decision": decision_kind},
            commit=True,
        )
        raise ActionAlreadyDecided(
            f"Pending action has already been decided (status: {action.status.value})."
        )

    now = datetime.now(UTC)

    if decision_kind == "reject":
        action.status = PendingActionStatus.rejected
        action.decided_by = actor.id
        action.decided_at = now
        action.decision_note = clean_note
        action.result = {**(action.result or {}), "outcome": "rejected"}

        _close_ticket_with_notification(
            db,
            ticket=ticket,
            actor=actor,
            notification_body=_format_customer_notification(
                action_type=action.action_type,
                order_number=order.order_number,
                outcome="rejected",
                decision_note=clean_note,
            ),
        )
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="pending_action_rejected",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={
                "ticket_id": str(ticket.id),
                "order_id": str(order.id),
                "decision_note": clean_note,
            },
        )
        await db.commit()
        hydrated = await _hydrate_pending_actions(db, [action])
        return hydrated[0]

    # Approval path: enforce role approval limit first.
    effective_amount = action.amount if action.amount is not None else order.total_amount
    if actor_role == Role.staff.value and effective_amount > settings.STAFF_APPROVAL_LIMIT:
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="approval_limit_exceeded",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={
                "amount": str(effective_amount),
                "staff_approval_limit": str(settings.STAFF_APPROVAL_LIMIT),
                "order_number": order.order_number,
            },
            commit=True,
        )
        raise ApprovalLimitExceeded(
            f"Amount {effective_amount} exceeds staff approval limit "
            f"({settings.STAFF_APPROVAL_LIMIT}). Admin approval required."
        )

    # Re-check deterministic eligibility at execution time inside the lock.
    has_refund = (
        await db.execute(
            select(Refund.id).where(
                Refund.order_id == order.id,
                Refund.status == RefundStatus.completed,
            ).limit(1)
        )
    ).scalar_one_or_none() is not None
    policy = await order_service.get_active_refund_policy(db)
    exec_action_kind: ActionKind = (
        "refund" if action.action_type == PendingActionType.refund else "cancel"
    )
    eligibility = evaluate_action_eligibility(
        order,
        policy,
        action_type=exec_action_kind,
        has_completed_refund=has_refund,
        now=now,
    )

    if not eligibility.eligible:
        action.status = PendingActionStatus.failed
        action.decided_by = actor.id
        action.decided_at = now
        action.decision_note = clean_note
        action.result = {
            **(action.result or {}),
            "outcome": "failed",
            "reason_code": eligibility.reason_code,
            "reason_message": eligibility.reason_message,
        }
        _close_ticket_with_notification(
            db,
            ticket=ticket,
            actor=actor,
            notification_body=_format_customer_notification(
                action_type=action.action_type,
                order_number=order.order_number,
                outcome="failed",
                reason_message=eligibility.reason_message,
            ),
        )
        await record_audit_async(
            db,
            actor_user_id=actor.id,
            actor_role=actor_role,
            action="pending_action_execution_failed",
            entity_type="pending_action",
            entity_id=str(action.id),
            payload={
                "order_id": str(order.id),
                "order_number": order.order_number,
                "reason_code": eligibility.reason_code,
            },
        )
        await db.commit()
        raise ExecutionEligibilityFailed(
            f"Cannot execute action: {eligibility.reason_message}",
            action=action,
        )

    # Execute mutation atomically inside this same DB transaction.
    mutation_payload: dict[str, Any] = {
        "order_id": str(order.id),
        "order_number": order.order_number,
        "action_type": action.action_type.value,
    }
    if action.action_type == PendingActionType.refund:
        order.status = OrderStatus.refunded
        refund = Refund(
            order_id=order.id,
            pending_action_id=action.id,
            customer_id=action.customer_id,
            amount=effective_amount,
            currency=order.currency,
            reason=str((action.result or {}).get("reason") or "Approved refund"),
            status=RefundStatus.completed,
            created_by=action.requested_by,
            approved_by=actor.id,
        )
        db.add(refund)
        await db.flush()
        mutation_payload["refund_id"] = str(refund.id)
        mutation_payload["amount"] = str(effective_amount)
    else:
        order.status = OrderStatus.cancelled
        shipment = (
            await db.execute(select(Shipment).where(Shipment.order_id == order.id))
        ).scalar_one_or_none()
        if shipment is not None:
            shipment.status = ShipmentStatus.cancelled

    action.status = PendingActionStatus.executed
    action.decided_by = actor.id
    action.decided_at = now
    action.decision_note = clean_note
    action.result = {
        **(action.result or {}),
        "outcome": "executed",
        **mutation_payload,
    }

    _close_ticket_with_notification(
        db,
        ticket=ticket,
        actor=actor,
        notification_body=_format_customer_notification(
            action_type=action.action_type,
            order_number=order.order_number,
            outcome="executed",
            decision_note=clean_note,
        ),
    )

    await record_audit_async(
        db,
        actor_user_id=actor.id,
        actor_role=actor_role,
        action="pending_action_approved",
        entity_type="pending_action",
        entity_id=str(action.id),
        payload={"ticket_id": str(ticket.id), "decision_note": clean_note},
    )
    await record_audit_async(
        db,
        actor_user_id=actor.id,
        actor_role=actor_role,
        action="pending_action_executed",
        entity_type="order",
        entity_id=str(order.id),
        payload=mutation_payload,
    )

    await db.commit()
    hydrated = await _hydrate_pending_actions(db, [action])
    return hydrated[0]

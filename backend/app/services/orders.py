"""Customer-scoped order, shipment, policy, and eligibility lookup service."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.roles import Role
from app.models.customer import Customer
from app.models.order import Order, OrderItem
from app.models.pending_action import PendingAction
from app.models.refund import Refund, RefundStatus
from app.models.refund_policy import RefundPolicy
from app.models.shipment import Shipment
from app.models.user import User
from app.schemas.order import CustomerOrderOut, OrderItemOut, ShipmentOut
from app.services.audit import record_audit_async
from app.services.eligibility import ActionKind, EligibilityDecision, evaluate_action_eligibility

_NUMERIC_ORDER_REF = re.compile(r"^#?(\d{3,10})$")


@dataclass(frozen=True)
class OrderLookupFailure:
    reason_code: str
    message: str


def normalize_order_reference(raw_ref: str) -> tuple[uuid.UUID | None, str]:
    """Parse either a UUID string or human-friendly order number (#1042 -> ORD-1042)."""
    cleaned = raw_ref.strip()
    try:
        return uuid.UUID(cleaned), cleaned
    except ValueError:
        pass

    num_match = _NUMERIC_ORDER_REF.match(cleaned)
    if num_match is not None:
        return None, f"ORD-{num_match.group(1)}"

    upper = cleaned.upper()
    if upper.startswith("#ORD-"):
        return None, upper[1:]
    return None, upper


async def get_customer_profile(db: AsyncSession, user: User) -> Customer | None:
    return (
        await db.execute(select(Customer).where(Customer.user_id == user.id))
    ).scalar_one_or_none()


async def get_active_refund_policy(db: AsyncSession) -> RefundPolicy | None:
    return (
        await db.execute(
            select(RefundPolicy)
            .where(RefundPolicy.is_active.is_(True))
            .order_by(RefundPolicy.updated_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def resolve_customer_order(
    db: AsyncSession,
    auth_user: User,
    order_ref: str,
) -> Order | OrderLookupFailure:
    """Resolve an order ONLY if owned by auth_user, logging any unauthorized attempt."""
    role_val = getattr(auth_user.role, "value", auth_user.role)
    if role_val != Role.customer.value:
        await record_audit_async(
            db,
            actor_user_id=auth_user.id,
            actor_role=str(role_val),
            action="non_customer_order_tool_denied",
            entity_type="order",
            entity_id=order_ref[:64] or "unknown",
            payload={"reason": "role_not_customer"},
            commit=True,
        )
        return OrderLookupFailure(
            reason_code="forbidden_role",
            message="Order lookup is only available for customer accounts.",
        )

    customer = await get_customer_profile(db, auth_user)
    if customer is None:
        await record_audit_async(
            db,
            actor_user_id=auth_user.id,
            actor_role=str(role_val),
            action="customer_profile_missing",
            entity_type="customer",
            entity_id=str(auth_user.id),
            payload={"order_ref": order_ref},
            commit=True,
        )
        return OrderLookupFailure(
            reason_code="customer_profile_missing",
            message="No customer billing profile is linked to your account.",
        )

    order_uuid, order_number = normalize_order_reference(order_ref)
    if order_uuid is not None:
        order = await db.get(Order, order_uuid)
    else:
        order = (
            await db.execute(select(Order).where(Order.order_number == order_number))
        ).scalar_one_or_none()

    if order is None:
        await record_audit_async(
            db,
            actor_user_id=auth_user.id,
            actor_role=str(role_val),
            action="order_lookup_not_found",
            entity_type="order",
            entity_id=order_number[:64] or "unknown",
            payload={"order_ref": order_ref},
            commit=True,
        )
        return OrderLookupFailure(
            reason_code="order_not_found",
            message="I couldn't find that order on your account.",
        )

    if order.customer_id != customer.id:
        await record_audit_async(
            db,
            actor_user_id=auth_user.id,
            actor_role=str(role_val),
            action="unauthorized_order_access",
            entity_type="order",
            entity_id=str(order.id),
            payload={"attempted_ref": order_ref, "owner_customer_id": str(order.customer_id)},
            commit=True,
        )
        return OrderLookupFailure(
            reason_code="unauthorized_order_access",
            message="I couldn't find that order on your account.",
        )

    return order


async def load_order_context(
    db: AsyncSession,
    order: Order,
) -> tuple[list[OrderItem], Shipment | None, bool, PendingAction | None]:
    items = list(
        (
            await db.execute(select(OrderItem).where(OrderItem.order_id == order.id))
        ).scalars().all()
    )
    shipment = (
        await db.execute(select(Shipment).where(Shipment.order_id == order.id))
    ).scalar_one_or_none()
    has_refund = (
        await db.execute(
            select(Refund.id).where(
                Refund.order_id == order.id,
                Refund.status == RefundStatus.completed,
            ).limit(1)
        )
    ).scalar_one_or_none() is not None
    latest_action = (
        await db.execute(
            select(PendingAction)
            .where(PendingAction.order_id == order.id)
            .order_by(PendingAction.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    return items, shipment, has_refund, latest_action


async def check_customer_order_eligibility(
    db: AsyncSession,
    auth_user: User,
    order_ref: str,
    *,
    action_type: ActionKind = "refund",
) -> tuple[Order, EligibilityDecision] | OrderLookupFailure:
    resolved = await resolve_customer_order(db, auth_user, order_ref)
    if isinstance(resolved, OrderLookupFailure):
        return resolved

    _, _, has_refund, _ = await load_order_context(db, resolved)
    policy = await get_active_refund_policy(db)
    decision = evaluate_action_eligibility(
        resolved,
        policy,
        action_type=action_type,
        has_completed_refund=has_refund,
    )
    await record_audit_async(
        db,
        actor_user_id=auth_user.id,
        actor_role=getattr(auth_user.role, "value", str(auth_user.role)),
        action="eligibility_checked",
        entity_type="order",
        entity_id=str(resolved.id),
        payload={
            "order_number": resolved.order_number,
            "action_type": action_type,
            "eligible": decision.eligible,
            "reason_code": decision.reason_code,
            "requires_approval_level": decision.requires_approval_level,
        },
        commit=True,
    )
    return resolved, decision


async def list_customer_orders(
    db: AsyncSession,
    auth_user: User,
    *,
    limit: int = 50,
) -> list[CustomerOrderOut]:
    customer = await get_customer_profile(db, auth_user)
    if customer is None:
        return []

    orders = list(
        (
            await db.execute(
                select(Order)
                .where(Order.customer_id == customer.id)
                .order_by(Order.placed_at.desc(), Order.order_number.desc())
                .limit(limit)
            )
        ).scalars().all()
    )
    if not orders:
        return []

    order_ids = [order.id for order in orders]
    items_by_order: dict[uuid.UUID, list[OrderItem]] = {}
    for item in (
        await db.execute(select(OrderItem).where(OrderItem.order_id.in_(order_ids)))
    ).scalars().all():
        items_by_order.setdefault(item.order_id, []).append(item)

    shipments_by_order = {
        s.order_id: s
        for s in (
            await db.execute(select(Shipment).where(Shipment.order_id.in_(order_ids)))
        ).scalars().all()
    }

    actions_by_order: dict[uuid.UUID, PendingAction] = {}
    for action_row in (
        await db.execute(
            select(PendingAction)
            .where(PendingAction.order_id.in_(order_ids))
            .order_by(PendingAction.created_at.desc())
        )
    ).scalars().all():
        actions_by_order.setdefault(action_row.order_id, action_row)

    results: list[CustomerOrderOut] = []
    for order in orders:
        shipment = shipments_by_order.get(order.id)
        pending_action = actions_by_order.get(order.id)
        results.append(
            CustomerOrderOut(
                id=order.id,
                order_number=order.order_number,
                status=order.status,
                currency=order.currency,
                total_amount=order.total_amount,
                placed_at=order.placed_at,
                delivered_at=order.delivered_at,
                items=[
                    OrderItemOut.model_validate(item)
                    for item in items_by_order.get(order.id, [])
                ],
                shipment=(
                    ShipmentOut.model_validate(shipment) if shipment is not None else None
                ),
                pending_action_status=(
                    pending_action.status.value if pending_action is not None else None
                ),
                pending_action_type=(
                    pending_action.action_type.value if pending_action is not None else None
                ),
            )
        )
    return results

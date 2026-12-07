"""Deterministic policy evaluation for refund and order cancellation requests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from app.core.config import settings
from app.models.order import Order, OrderStatus
from app.models.refund_policy import RefundPolicy

ApprovalLevel = Literal["staff", "admin"]
ActionKind = Literal["refund", "cancel"]


@dataclass(frozen=True)
class EligibilityDecision:
    eligible: bool
    reason_code: str
    reason_message: str
    requires_approval_level: ApprovalLevel
    refund_window_days: int
    staff_approval_limit: Decimal


def _approval_level(amount: Decimal, staff_limit: Decimal) -> ApprovalLevel:
    return "admin" if amount > staff_limit else "staff"


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def evaluate_action_eligibility(
    order: Order,
    policy: RefundPolicy | None,
    *,
    action_type: ActionKind,
    has_completed_refund: bool = False,
    now: datetime | None = None,
) -> EligibilityDecision:
    """Evaluate order eligibility using deterministic database policy and order state."""
    current_time = _utc(now or datetime.now(UTC))
    window_days = policy.refund_window_days if policy is not None else settings.DEFAULT_REFUND_WINDOW_DAYS
    staff_limit = policy.staff_approval_limit if policy is not None else settings.STAFF_APPROVAL_LIMIT
    approval_level = _approval_level(order.total_amount, staff_limit)

    if policy is None or not policy.is_active:
        return EligibilityDecision(
            eligible=False,
            reason_code="policy_unavailable",
            reason_message="No active refund policy is configured.",
            requires_approval_level=approval_level,
            refund_window_days=window_days,
            staff_approval_limit=staff_limit,
        )

    status_value = order.status.value if hasattr(order.status, "value") else str(order.status)

    if action_type == "refund":
        if status_value == OrderStatus.refunded.value or has_completed_refund:
            return EligibilityDecision(
                eligible=False,
                reason_code="already_refunded",
                reason_message="This order has already been refunded.",
                requires_approval_level=approval_level,
                refund_window_days=window_days,
                staff_approval_limit=staff_limit,
            )
        if status_value == OrderStatus.cancelled.value:
            return EligibilityDecision(
                eligible=False,
                reason_code="order_cancelled",
                reason_message="Cancelled orders cannot be refunded.",
                requires_approval_level=approval_level,
                refund_window_days=window_days,
                staff_approval_limit=staff_limit,
            )
        if status_value not in policy.allow_refund_statuses:
            return EligibilityDecision(
                eligible=False,
                reason_code="not_delivered",
                reason_message="Only delivered orders are eligible for a refund.",
                requires_approval_level=approval_level,
                refund_window_days=window_days,
                staff_approval_limit=staff_limit,
            )
        if order.delivered_at is None:
            return EligibilityDecision(
                eligible=False,
                reason_code="missing_delivery_date",
                reason_message="Delivery date is unavailable for refund eligibility verification.",
                requires_approval_level=approval_level,
                refund_window_days=window_days,
                staff_approval_limit=staff_limit,
            )
        age = current_time - _utc(order.delivered_at)
        if age > timedelta(days=window_days):
            return EligibilityDecision(
                eligible=False,
                reason_code="outside_refund_window",
                reason_message=(
                    f"Order was delivered more than {window_days} days ago and is outside the refund window."
                ),
                requires_approval_level=approval_level,
                refund_window_days=window_days,
                staff_approval_limit=staff_limit,
            )
        return EligibilityDecision(
            eligible=True,
            reason_code="eligible",
            reason_message="Order is eligible for refund subject to human approval.",
            requires_approval_level=approval_level,
            refund_window_days=window_days,
            staff_approval_limit=staff_limit,
        )

    # action_type == "cancel"
    if status_value == OrderStatus.cancelled.value:
        return EligibilityDecision(
            eligible=False,
            reason_code="already_cancelled",
            reason_message="This order has already been cancelled.",
            requires_approval_level=approval_level,
            refund_window_days=window_days,
            staff_approval_limit=staff_limit,
        )
    if status_value == OrderStatus.refunded.value or has_completed_refund:
        return EligibilityDecision(
            eligible=False,
            reason_code="already_refunded",
            reason_message="Refunded orders cannot be cancelled.",
            requires_approval_level=approval_level,
            refund_window_days=window_days,
            staff_approval_limit=staff_limit,
        )
    if status_value not in policy.allow_cancel_statuses:
        return EligibilityDecision(
            eligible=False,
            reason_code="cannot_cancel_after_shipment",
            reason_message="Orders can only be cancelled before they ship.",
            requires_approval_level=approval_level,
            refund_window_days=window_days,
            staff_approval_limit=staff_limit,
        )
    return EligibilityDecision(
        eligible=True,
        reason_code="eligible",
        reason_message="Order is eligible for cancellation subject to human approval.",
        requires_approval_level=approval_level,
        refund_window_days=window_days,
        staff_approval_limit=staff_limit,
    )

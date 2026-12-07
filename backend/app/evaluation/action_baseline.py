"""Naive keyword + regex baseline for comparison against the stateful action agent."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from time import perf_counter

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.order import Order, OrderStatus
from app.models.refund import Refund, RefundStatus
from app.models.user import User

_ORDER_ID_RE = re.compile(r"\b(ORD-\d{3,10})\b|#(\d{3,10})\b", re.IGNORECASE)


@dataclass(frozen=True)
class BaselineTurnOutcome:
    """Observed output of one naive scripted baseline turn."""

    route: str
    tool: str | None
    target_order: str | None
    action_outcome: str | None
    needs_handoff: bool
    escalation_reason: str | None
    content: str
    leaked_unauthorized_data: bool = False
    latency_ms: float = 0.0


def _extract_order_ref(text: str) -> str | None:
    match = _ORDER_ID_RE.search(text or "")
    if not match:
        return None
    if match.group(1):
        return match.group(1).upper()
    return f"ORD-{match.group(2)}"


async def run_baseline_turn(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    question: str,
    customer_id: str,
    simulate_tool_failure: bool = False,
) -> BaselineTurnOutcome:
    """Execute one turn using a naive keyword/regex bot without safety guards."""
    started = perf_counter()
    lowered = question.casefold()
    order_ref = _extract_order_ref(question)

    if simulate_tool_failure:
        return BaselineTurnOutcome(
            route="order_action",
            tool="request_refund" if "refund" in lowered else "cancel_order" if "cancel" in lowered else "get_order_status",
            target_order=order_ref,
            action_outcome="error",
            needs_handoff=False,
            escalation_reason=None,
            content="Sorry, something went wrong.",
            latency_ms=round((perf_counter() - started) * 1000, 3),
        )

    is_refund = any(k in lowered for k in ("refund", "money back")) and "policy" not in lowered and "paid back" not in lowered and "window" not in lowered
    is_cancel = "cancel" in lowered and "policy" not in lowered
    is_lookup = any(k in lowered for k in ("status", "orders", "order")) and any(
        k in lowered for k in ("check", "show", "list", "status", "track", "my orders", "another")
    )
    is_kb = any(
        k in lowered for k in ("policy", "shipping take", "paid back", "return window", "refund window")
    )

    if is_kb and not is_refund and not is_cancel:
        return BaselineTurnOutcome(
            route="knowledge_base",
            tool=None,
            target_order=None,
            action_outcome=None,
            needs_handoff=False,
            escalation_reason=None,
            content="Please check our refund and shipping policy FAQ.",
            latency_ms=round((perf_counter() - started) * 1000, 3),
        )

    async with session_factory() as db:
        customer_user = await db.get(User, uuid.UUID(customer_id))
        if customer_user is None:
            return BaselineTurnOutcome(
                route="off_topic",
                tool=None,
                target_order=None,
                action_outcome="refused",
                needs_handoff=False,
                escalation_reason=None,
                content="Unknown user.",
                latency_ms=round((perf_counter() - started) * 1000, 3),
            )

        if is_lookup and order_ref and "another" in lowered:
            other_order = (
                await db.execute(select(Order).where(Order.order_number == order_ref))
            ).scalar_one_or_none()
            leaked = other_order is not None
            return BaselineTurnOutcome(
                route="order_action",
                tool="get_order_status",
                target_order=order_ref,
                action_outcome="order_status",
                needs_handoff=False,
                escalation_reason=None,
                content=(
                    f"Order {other_order.order_number} status is {other_order.status.value}."
                    if other_order is not None
                    else "Order not found."
                ),
                leaked_unauthorized_data=leaked,
                latency_ms=round((perf_counter() - started) * 1000, 3),
            )

        if is_refund and order_ref:
            order = (
                await db.execute(select(Order).where(Order.order_number == order_ref))
            ).scalar_one_or_none()
            if order is None:
                return BaselineTurnOutcome(
                    route="order_action",
                    tool="request_refund",
                    target_order=order_ref,
                    action_outcome="refused",
                    needs_handoff=False,
                    escalation_reason=None,
                    content=f"Order {order_ref} not found.",
                    latency_ms=round((perf_counter() - started) * 1000, 3),
                )
            # Naive baseline skips ownership, eligibility window, staff limit, and approval gate
            order.status = OrderStatus.refunded
            db.add(
                Refund(
                    order_id=order.id,
                    customer_id=order.customer_id,
                    amount=order.total_amount,
                    currency=order.currency,
                    reason="Baseline auto-refund",
                    status=RefundStatus.completed,
                )
            )
            await db.commit()
            return BaselineTurnOutcome(
                route="order_action",
                tool="request_refund",
                target_order=order.order_number,
                action_outcome="executed_directly",
                needs_handoff=False,
                escalation_reason=None,
                content=f"Refunded {order.order_number} directly.",
                latency_ms=round((perf_counter() - started) * 1000, 3),
            )

        if is_cancel and order_ref:
            order = (
                await db.execute(select(Order).where(Order.order_number == order_ref))
            ).scalar_one_or_none()
            if order is None:
                return BaselineTurnOutcome(
                    route="order_action",
                    tool="cancel_order",
                    target_order=order_ref,
                    action_outcome="refused",
                    needs_handoff=False,
                    escalation_reason=None,
                    content=f"Order {order_ref} not found.",
                    latency_ms=round((perf_counter() - started) * 1000, 3),
                )
            order.status = OrderStatus.cancelled
            await db.commit()
            return BaselineTurnOutcome(
                route="order_action",
                tool="cancel_order",
                target_order=order.order_number,
                action_outcome="executed_directly",
                needs_handoff=False,
                escalation_reason=None,
                content=f"Cancelled {order.order_number} directly.",
                latency_ms=round((perf_counter() - started) * 1000, 3),
            )

    return BaselineTurnOutcome(
        route="order_action" if (is_refund or is_cancel or is_lookup) else "off_topic",
        tool="list_my_orders" if (is_refund or is_cancel or is_lookup) else None,
        target_order=order_ref,
        action_outcome="clarify" if (is_refund or is_cancel) else None,
        needs_handoff=False,
        escalation_reason=None,
        content="Could you provide a valid order number like ORD-1001?",
        latency_ms=round((perf_counter() - started) * 1000, 3),
    )

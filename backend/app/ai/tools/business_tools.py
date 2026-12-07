"""Typed read-only business tools with authenticated customer scoping."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictStr
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User
from app.services import orders as order_service
from app.services import pending_actions as pending_service


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ListMyOrdersInput(ToolInput):
    limit: int = Field(default=10, ge=1, le=50)


class GetOrderStatusInput(ToolInput):
    order_id: StrictStr = Field(min_length=3, max_length=64)


class GetRefundEligibilityInput(ToolInput):
    order_id: StrictStr = Field(min_length=3, max_length=64)


class OrderSummaryItem(BaseModel):
    id: UUID
    order_number: str
    status: str
    currency: str
    total_amount: Decimal
    item_summary: str
    placed_at: datetime
    delivered_at: datetime | None


class ListMyOrdersOutput(BaseModel):
    orders: list[OrderSummaryItem]


class OrderStatusOutput(BaseModel):
    ok: Literal[True] = True
    id: UUID
    order_number: str
    status: str
    currency: str
    total_amount: Decimal
    item_summary: str
    carrier: str | None
    tracking_number: str | None
    shipment_status: str | None
    placed_at: datetime
    delivered_at: datetime | None
    pending_action_status: str | None = None
    order_note: str | None = None


class RefundEligibilityOutput(BaseModel):
    ok: Literal[True] = True
    order_id: UUID
    order_number: str
    eligible: bool
    reason_code: str
    reason_message: str
    requires_approval_level: Literal["staff", "admin"]
    refund_window_days: int
    staff_approval_limit: Decimal


class ToolRefusalOutput(BaseModel):
    ok: Literal[False] = False
    reason_code: str
    message: str


class RequestRefundInput(ToolInput):
    order_id: StrictStr = Field(min_length=3, max_length=64)
    reason: StrictStr | None = Field(default=None, max_length=500)
    request_id: StrictStr | None = Field(default=None, max_length=120)


class CancelOrderInput(ToolInput):
    order_id: StrictStr = Field(min_length=3, max_length=64)
    reason: StrictStr | None = Field(default=None, max_length=500)
    request_id: StrictStr | None = Field(default=None, max_length=120)


class WriteActionToolOutput(BaseModel):
    status: Literal["pending_staff_approval", "ineligible", "refused"]
    message: str
    reason_code: str
    order_id: UUID | None = None
    order_number: str | None = None
    pending_action_id: UUID | None = None
    ticket_id: UUID | None = None
    requires_approval_level: Literal["staff", "admin"] | None = None
    idempotency_key: str | None = None
    idempotent_replay: bool = False


async def list_my_orders(
    db: AsyncSession,
    auth_user: User,
    params: ListMyOrdersInput | None = None,
) -> ListMyOrdersOutput:
    """List orders belonging strictly to the authenticated customer."""
    limit = params.limit if params is not None else 10
    rows = await order_service.list_customer_orders(db, auth_user, limit=limit)
    summaries = [
        OrderSummaryItem(
            id=row.id,
            order_number=row.order_number,
            status=row.status.value,
            currency=row.currency,
            total_amount=row.total_amount,
            item_summary=", ".join(
                f"{item.product_name} (x{item.quantity})" for item in row.items
            ),
            placed_at=row.placed_at,
            delivered_at=row.delivered_at,
        )
        for row in rows
    ]
    return ListMyOrdersOutput(orders=summaries)


async def get_order_status(
    db: AsyncSession,
    auth_user: User,
    params: GetOrderStatusInput,
) -> OrderStatusOutput | ToolRefusalOutput:
    """Look up order and shipment status for an order owned by auth_user."""
    resolved = await order_service.resolve_customer_order(db, auth_user, params.order_id)
    if isinstance(resolved, order_service.OrderLookupFailure):
        return ToolRefusalOutput(
            reason_code=resolved.reason_code,
            message=resolved.message,
        )

    items, shipment, _, latest_action = await order_service.load_order_context(db, resolved)
    return OrderStatusOutput(
        id=resolved.id,
        order_number=resolved.order_number,
        status=resolved.status.value,
        currency=resolved.currency,
        total_amount=resolved.total_amount,
        item_summary=", ".join(f"{i.product_name} (x{i.quantity})" for i in items),
        carrier=shipment.carrier if shipment is not None else None,
        tracking_number=shipment.tracking_number if shipment is not None else None,
        shipment_status=shipment.status.value if shipment is not None else None,
        placed_at=resolved.placed_at,
        delivered_at=resolved.delivered_at,
        pending_action_status=latest_action.status.value if latest_action is not None else None,
        order_note=resolved.notes,
    )


async def get_refund_eligibility(
    db: AsyncSession,
    auth_user: User,
    params: GetRefundEligibilityInput,
) -> RefundEligibilityOutput | ToolRefusalOutput:
    """Run deterministic refund eligibility on an order owned by auth_user."""
    checked = await order_service.check_customer_order_eligibility(
        db,
        auth_user,
        params.order_id,
        action_type="refund",
    )
    if isinstance(checked, order_service.OrderLookupFailure):
        return ToolRefusalOutput(
            reason_code=checked.reason_code,
            message=checked.message,
        )

    order, decision = checked
    return RefundEligibilityOutput(
        order_id=order.id,
        order_number=order.order_number,
        eligible=decision.eligible,
        reason_code=decision.reason_code,
        reason_message=decision.reason_message,
        requires_approval_level=decision.requires_approval_level,
        refund_window_days=decision.refund_window_days,
        staff_approval_limit=decision.staff_approval_limit,
    )


async def request_refund(
    db: AsyncSession,
    auth_user: User,
    params: RequestRefundInput,
    *,
    redis: Redis | None = None,
) -> WriteActionToolOutput:
    """Propose a ticketed refund request (never executes directly)."""
    res = await pending_service.request_write_action(
        db,
        auth_user=auth_user,
        order_ref=params.order_id,
        action_type="refund",
        reason=params.reason,
        request_id=params.request_id,
        redis=redis,
    )
    return WriteActionToolOutput(
        status=res.status,
        message=res.message,
        reason_code=res.reason_code,
        order_id=res.order_id,
        order_number=res.order_number,
        pending_action_id=res.pending_action_id,
        ticket_id=res.ticket_id,
        requires_approval_level=res.requires_approval_level,
        idempotency_key=res.idempotency_key,
        idempotent_replay=res.idempotent_replay,
    )


async def cancel_order(
    db: AsyncSession,
    auth_user: User,
    params: CancelOrderInput,
    *,
    redis: Redis | None = None,
) -> WriteActionToolOutput:
    """Propose a ticketed order cancellation request (never executes directly)."""
    res = await pending_service.request_write_action(
        db,
        auth_user=auth_user,
        order_ref=params.order_id,
        action_type="cancel",
        reason=params.reason,
        request_id=params.request_id,
        redis=redis,
    )
    return WriteActionToolOutput(
        status=res.status,
        message=res.message,
        reason_code=res.reason_code,
        order_id=res.order_id,
        order_number=res.order_number,
        pending_action_id=res.pending_action_id,
        ticket_id=res.ticket_id,
        requires_approval_level=res.requires_approval_level,
        idempotency_key=res.idempotency_key,
        idempotent_replay=res.idempotent_replay,
    )

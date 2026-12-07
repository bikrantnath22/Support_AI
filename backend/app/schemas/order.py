"""Schemas for customer order listing and status endpoints."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.models.order import OrderStatus
from app.models.shipment import ShipmentStatus


class OrderItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    sku: str
    product_name: str
    quantity: int
    unit_price: Decimal


class ShipmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    carrier: str
    tracking_number: str
    status: ShipmentStatus
    shipped_at: datetime | None
    delivered_at: datetime | None


class CustomerOrderOut(BaseModel):
    id: UUID
    order_number: str
    status: OrderStatus
    currency: str
    total_amount: Decimal
    placed_at: datetime
    delivered_at: datetime | None
    items: list[OrderItemOut]
    shipment: ShipmentOut | None
    pending_action_status: str | None = None
    pending_action_type: str | None = None

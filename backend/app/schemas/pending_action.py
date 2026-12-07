"""Schemas for pending write actions, approvals, audit logs, and refund policies."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.models.pending_action import PendingActionStatus, PendingActionType


class ActionDecisionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    decision_note: str | None = Field(default=None, max_length=2000)


class PendingActionOut(BaseModel):
    id: UUID
    ticket_id: UUID
    customer_id: UUID
    order_id: UUID
    action_type: PendingActionType
    amount: Decimal | None
    status: PendingActionStatus
    idempotency_key: str
    requested_by: UUID
    decided_by: UUID | None
    decided_at: datetime | None
    decision_note: str | None
    result: dict[str, Any] | None
    created_at: datetime
    # Context fields for staff & admin workflows
    order_number: str
    order_status: str
    order_currency: str
    order_items_summary: str
    customer_email: str
    customer_name: str | None
    ticket_subject: str
    ticket_status: str
    assignee_id: UUID | None
    eligibility_eligible: bool
    eligibility_reason_code: str
    eligibility_reason_message: str
    requires_approval_level: str
    staff_recommended: bool = False
    staff_recommended_by: str | None = None
    staff_recommended_at: str | None = None
    staff_recommendation_note: str | None = None


class AuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    actor_user_id: UUID | None
    actor_role: str
    action: str
    entity_type: str
    entity_id: str
    payload: dict[str, Any]
    created_at: datetime


class RefundPolicyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    refund_window_days: int
    staff_approval_limit: Decimal
    allow_refund_statuses: list[str]
    allow_cancel_statuses: list[str]
    is_active: bool
    effective_staff_approval_limit: Decimal
    currency: str

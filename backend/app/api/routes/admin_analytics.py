"""Admin-only operational summaries for tickets and model usage."""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import and_, case, desc, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.core.roles import Role
from app.db.session import get_db
from app.models.model_usage_event import ModelUsageEvent
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User


router = APIRouter(prefix="/api/admin/analytics", tags=["admin analytics"])


_MODEL_PRICES_PER_MILLION = {
    ("groq", "openai/gpt-oss-20b"): (0.075, 0.30),
    ("groq", "qwen/qwen3.8-27b"): (0.80, 4.00),
}


def _estimate_cost_usd(
    provider: str,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    calls_without_usage: int,
) -> float | None:
    """Estimate standard per-token cost when rate and usage data are complete."""
    rates = _MODEL_PRICES_PER_MILLION.get((provider, model_name))
    if rates is None or calls_without_usage > 0:
        return None

    input_rate, output_rate = rates
    cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return round(cost, 8)


class StaffResolutionSummary(BaseModel):
    staff_id: UUID
    staff_name: str | None
    email: str
    resolved_tickets: int


class ModelUsageSummary(BaseModel):
    provider: str
    model_name: str
    agent_name: str
    calls: int
    successful_calls: int
    failed_calls: int
    calls_with_usage: int
    calls_without_usage: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    average_latency_ms: float | None
    estimated_cost_usd: float | None


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _date_filters(
    column: Any,
    start_at: datetime | None,
    end_at: datetime | None,
) -> list[Any]:
    filters: list[Any] = []
    if start_at is not None:
        filters.append(column >= start_at)
    if end_at is not None:
        filters.append(column <= end_at)
    return filters


def _validate_date_range(
    start_at: datetime | None,
    end_at: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    start_at = _utc(start_at)
    end_at = _utc(end_at)
    if start_at is not None and end_at is not None and start_at > end_at:
        raise HTTPException(422, "start_at must be earlier than end_at")
    return start_at, end_at


@router.get("/staff-resolutions", response_model=list[StaffResolutionSummary])
async def staff_resolution_summary(
    start_at: datetime | None = Query(None),
    end_at: datetime | None = Query(None),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Count distinct tickets resolved by each staff account in the period."""
    start_at, end_at = _validate_date_range(start_at, end_at)

    event_conditions = [
        TicketEvent.actor_id == User.id,
        TicketEvent.event_type == EventType.status_changed,
        TicketEvent.actor_type == ActorType.human,
        TicketEvent.to_value == "resolved",
        *_date_filters(TicketEvent.created_at, start_at, end_at),
    ]
    resolved_count = func.count(
        distinct(TicketEvent.ticket_id)
    ).label("resolved_tickets")

    statement = (
        select(
            User.id.label("staff_id"),
            User.full_name.label("staff_name"),
            User.email.label("email"),
            resolved_count,
        )
        .outerjoin(TicketEvent, and_(*event_conditions))
        .where(User.role == Role.staff.value)
        .group_by(User.id, User.full_name, User.email)
        .order_by(desc(resolved_count), User.email.asc())
    )

    rows = (await db.execute(statement)).all()
    return [
        StaffResolutionSummary(
            staff_id=row.staff_id,
            staff_name=row.staff_name,
            email=row.email,
            resolved_tickets=row.resolved_tickets,
        )
        for row in rows
    ]


@router.get("/model-usage", response_model=list[ModelUsageSummary])
async def model_usage_summary(
    start_at: datetime | None = Query(None),
    end_at: datetime | None = Query(None),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Aggregate production model usage by provider, model, and agent."""
    start_at, end_at = _validate_date_range(start_at, end_at)

    calls = func.count(ModelUsageEvent.id).label("calls")
    successful_calls = func.count(
        case((ModelUsageEvent.success.is_(True), ModelUsageEvent.id))
    ).label("successful_calls")
    failed_calls = func.count(
        case((ModelUsageEvent.success.is_(False), ModelUsageEvent.id))
    ).label("failed_calls")
    calls_with_usage = func.count(
        case((ModelUsageEvent.usage_available.is_(True), ModelUsageEvent.id))
    ).label("calls_with_usage")
    calls_without_usage = func.count(
        case((ModelUsageEvent.usage_available.is_(False), ModelUsageEvent.id))
    ).label("calls_without_usage")

    statement = (
        select(
            ModelUsageEvent.provider,
            ModelUsageEvent.model_name,
            ModelUsageEvent.agent_name,
            calls,
            successful_calls,
            failed_calls,
            calls_with_usage,
            calls_without_usage,
            func.coalesce(func.sum(ModelUsageEvent.input_tokens), 0).label(
                "input_tokens"
            ),
            func.coalesce(func.sum(ModelUsageEvent.output_tokens), 0).label(
                "output_tokens"
            ),
            func.coalesce(func.sum(ModelUsageEvent.total_tokens), 0).label(
                "total_tokens"
            ),
            func.avg(ModelUsageEvent.latency_ms).label("average_latency_ms"),
        )
        .where(
            *_date_filters(ModelUsageEvent.created_at, start_at, end_at)
        )
        .group_by(
            ModelUsageEvent.provider,
            ModelUsageEvent.model_name,
            ModelUsageEvent.agent_name,
        )
        .order_by(
            ModelUsageEvent.provider,
            ModelUsageEvent.model_name,
            ModelUsageEvent.agent_name,
        )
    )

    rows = (await db.execute(statement)).all()
    return [
        ModelUsageSummary(
            provider=row.provider,
            model_name=row.model_name,
            agent_name=row.agent_name,
            calls=row.calls,
            successful_calls=row.successful_calls,
            failed_calls=row.failed_calls,
            calls_with_usage=row.calls_with_usage,
            calls_without_usage=row.calls_without_usage,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            total_tokens=row.total_tokens,
            average_latency_ms=(
                float(row.average_latency_ms)
                if row.average_latency_ms is not None
                else None
            ),
            estimated_cost_usd=_estimate_cost_usd(
                row.provider,
                row.model_name,
                row.input_tokens,
                row.output_tokens,
                row.calls_without_usage,
            ),
        )
        for row in rows
    ]

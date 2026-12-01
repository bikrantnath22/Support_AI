"""Admin-only operational summaries for tickets and model usage."""

import logging
from datetime import datetime, timezone
from math import floor
from typing import Any
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import and_, case, desc, distinct, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_admin
from app.core.config import settings
from app.core.roles import Role
from app.db.session import get_db
from app.models.chat_turn_usage import ChatTurnUsage
from app.models.model_usage_event import ModelUsageEvent
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User


router = APIRouter(prefix="/api/admin/analytics", tags=["admin analytics"])
logger = logging.getLogger(__name__)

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
    rates = _MODEL_PRICES_PER_MILLION.get((provider, model_name))
    if rates is None or calls_without_usage > 0:
        return None

    input_rate, output_rate = rates
    cost = (
        input_tokens * input_rate
        + output_tokens * output_rate
    ) / 1_000_000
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


class TurnUsageGroup(BaseModel):
    key: str
    turns: int
    turns_with_complete_usage: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    p50_tokens_per_turn: float | None
    p95_tokens_per_turn: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    estimated_cost_usd: float | None


class TurnUsageReport(BaseModel):
    overall: TurnUsageGroup
    by_route: list[TurnUsageGroup]
    by_outcome: list[TurnUsageGroup]


class GrafanaAlert(BaseModel):
    uid: str
    title: str
    state: str
    health: str | None
    last_evaluation_time: str | None
    last_error: str | None
    firing_count: int
    pending_count: int


class GrafanaAlertReport(BaseModel):
    configured: bool
    available: bool
    checked_at: datetime
    grafana_url: str | None
    alerts: list[GrafanaAlert]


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


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _estimate_event_cost(event: ModelUsageEvent) -> float | None:
    rates = _MODEL_PRICES_PER_MILLION.get((event.provider, event.model_name))
    if (
        rates is None
        or not event.usage_available
        or event.input_tokens is None
        or event.output_tokens is None
    ):
        return None
    input_rate, output_rate = rates
    return (
        event.input_tokens * input_rate + event.output_tokens * output_rate
    ) / 1_000_000


def _summarize_turn_group(key: str, rows: list[dict[str, Any]]) -> TurnUsageGroup:
    complete_rows = [row for row in rows if row["complete"]]
    costs = [row["cost"] for row in rows]
    return TurnUsageGroup(
        key=key,
        turns=len(rows),
        turns_with_complete_usage=len(complete_rows),
        input_tokens=sum(row["input_tokens"] for row in rows),
        output_tokens=sum(row["output_tokens"] for row in rows),
        total_tokens=sum(row["total_tokens"] for row in rows),
        p50_tokens_per_turn=_percentile(
            [float(row["total_tokens"]) for row in complete_rows], 0.50
        ),
        p95_tokens_per_turn=_percentile(
            [float(row["total_tokens"]) for row in complete_rows], 0.95
        ),
        p50_latency_ms=_percentile(
            [float(row["latency_ms"]) for row in rows], 0.50
        ),
        p95_latency_ms=_percentile(
            [float(row["latency_ms"]) for row in rows], 0.95
        ),
        estimated_cost_usd=(
            round(sum(costs), 8)
            if all(cost is not None for cost in costs)
            else None
        ),
    )


@router.get("/turn-usage", response_model=TurnUsageReport)
async def turn_usage_summary(
    start_at: datetime | None = Query(None),
    end_at: datetime | None = Query(None),
    admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Aggregate end-to-end latency, token usage, and cost per chat turn."""
    start_at, end_at = _validate_date_range(start_at, end_at)
    turn_rows = (
        await db.execute(
            select(
                ChatTurnUsage.id,
                ChatTurnUsage.route,
                ChatTurnUsage.outcome,
                ChatTurnUsage.latency_ms,
            ).where(*_date_filters(ChatTurnUsage.created_at, start_at, end_at))
        )
    ).all()

    turn_ids = [row.id for row in turn_rows]
    events_by_turn: dict[UUID, list[ModelUsageEvent]] = {}
    if turn_ids:
        events = (
            await db.execute(
                select(ModelUsageEvent).where(
                    ModelUsageEvent.turn_id.in_(turn_ids)
                )
            )
        ).scalars().all()
        for event in events:
            if event.turn_id is not None:
                events_by_turn.setdefault(event.turn_id, []).append(event)

    turn_summaries: list[dict[str, Any]] = []
    for turn in turn_rows:
        events = events_by_turn.get(turn.id, [])
        complete = bool(events) and all(
            event.usage_available
            and event.input_tokens is not None
            and event.output_tokens is not None
            for event in events
        )
        input_tokens = sum(event.input_tokens or 0 for event in events)
        output_tokens = sum(event.output_tokens or 0 for event in events)
        total_tokens = sum(
            event.total_tokens
            if event.total_tokens is not None
            else (event.input_tokens or 0) + (event.output_tokens or 0)
            for event in events
        )
        event_costs = [_estimate_event_cost(event) for event in events]
        turn_summaries.append(
            {
                "route": turn.route or "unknown",
                "outcome": turn.outcome or "unknown",
                "latency_ms": turn.latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "complete": complete,
                "cost": (
                    sum(event_costs)
                    if all(cost is not None for cost in event_costs)
                    else None
                ),
            }
        )

    def grouped_by(field: str) -> list[TurnUsageGroup]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in turn_summaries:
            groups.setdefault(row[field], []).append(row)
        return [
            _summarize_turn_group(key, groups[key])
            for key in sorted(groups)
        ]

    return TurnUsageReport(
        overall=_summarize_turn_group("all", turn_summaries),
        by_route=grouped_by("route"),
        by_outcome=grouped_by("outcome"),
    )


async def _fetch_grafana_alert_rules(
    grafana_url: str,
    api_token: str,
) -> list[dict[str, Any]]:
    """Fetch read-only alert rule evaluation status from Grafana's ruler API."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        response = await client.get(
            f"{grafana_url.rstrip('/')}/api/prometheus/grafana/api/v1/rules",
            headers={"Authorization": f"Bearer {api_token}"},
        )
        response.raise_for_status()
        payload = response.json()

    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict):
            payload = data.get("groups", [])
        else:
            payload = payload.get("groups", [])
    if not isinstance(payload, list):
        raise ValueError("Grafana returned an unexpected alert-rule response")

    alert_rules: list[dict[str, Any]] = []
    for group in payload:
        if not isinstance(group, dict):
            continue
        rules = group.get("rules", [])
        if not isinstance(rules, list):
            continue
        alert_rules.extend(
            rule
            for rule in rules
            if isinstance(rule, dict)
            and rule.get("type") != "recording"
            and rule.get("record") is None
        )
    return alert_rules


def _grafana_state(value: Any) -> str:
    normalized = str(value or "unknown").strip().casefold().replace(" ", "_")
    aliases = {
        "normal": "normal",
        "inactive": "normal",
        "healthy": "normal",
        "ok": "normal",
        "pending": "pending",
        "firing": "firing",
        "alerting": "firing",
        "recovering": "recovering",
        "error": "error",
        "no_data": "no_data",
        "nodata": "no_data",
    }
    return aliases.get(normalized, "unknown")


def _grafana_alert(rule: dict[str, Any]) -> GrafanaAlert:
    status = rule.get("status")
    status = status if isinstance(status, dict) else {}
    state = rule.get("state", status.get("state"))
    health = rule.get("health", status.get("health"))
    last_evaluation = rule.get(
        "lastEvaluationTime",
        rule.get("lastEvaluation", rule.get("last_evaluation_time")),
    )
    last_error = rule.get("lastError", rule.get("last_error"))
    return GrafanaAlert(
        uid=str(rule.get("uid") or rule.get("id") or ""),
        title=str(rule.get("title") or rule.get("name") or "Untitled alert"),
        state=_grafana_state(state),
        health=str(health) if health is not None else None,
        last_evaluation_time=(
            str(last_evaluation) if last_evaluation is not None else None
        ),
        last_error=str(last_error) if last_error is not None else None,
        firing_count=int(rule.get("firing_count", rule.get("firingCount", 0)) or 0),
        pending_count=int(rule.get("pending_count", rule.get("pendingCount", 0)) or 0),
    )


@router.get("/grafana-alerts", response_model=GrafanaAlertReport)
async def grafana_alerts(
    admin: User = Depends(require_admin),
):
    """Return read-only alert rule status from the configured Grafana instance."""
    checked_at = datetime.now(timezone.utc)
    configured_token = settings.GRAFANA_API_TOKEN
    public_url = (
        settings.GRAFANA_PUBLIC_URL or settings.GRAFANA_URL
    ).rstrip("/")
    if configured_token is None:
        return GrafanaAlertReport(
            configured=False,
            available=False,
            checked_at=checked_at,
            grafana_url=public_url or None,
            alerts=[],
        )

    try:
        rules = await _fetch_grafana_alert_rules(
            settings.GRAFANA_URL,
            configured_token.get_secret_value(),
        )
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Grafana alert lookup failed: %s", type(exc).__name__)
        return GrafanaAlertReport(
            configured=True,
            available=False,
            checked_at=checked_at,
            grafana_url=public_url or None,
            alerts=[],
        )

    alerts = [
        _grafana_alert(rule)
        for rule in rules
        if rule.get("record") is None
    ]
    return GrafanaAlertReport(
        configured=True,
        available=True,
        checked_at=checked_at,
        grafana_url=public_url or None,
        alerts=alerts,
    )

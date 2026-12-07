"""Timeout and bounded exponential-backoff retry wrapper for business tools."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.ticket import EscalationReason, Ticket, TicketPriority, TicketStatus, TicketType
from app.models.ticket_event import ActorType, EventType, TicketEvent
from app.models.user import User
from app.services.audit import record_audit_async

logger = logging.getLogger(__name__)


class TransientToolError(RuntimeError):
    """Retryable infrastructure or downstream error raised during tool execution."""


@dataclass(frozen=True)
class ToolEscalationFallback:
    escalated: bool
    ticket_id: str
    escalation_reason: str
    message: str


async def execute_with_reliability[T](
    db: AsyncSession,
    *,
    auth_user: User,
    tool_name: str,
    operation: Callable[[], Awaitable[T]],
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    backoff_base_seconds: float = 0.05,
    customer_question: str = "",
) -> T | ToolEscalationFallback:
    """Run an async tool with timeout and bounded retries; escalate cleanly if exhausted."""
    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else settings.BUSINESS_TOOL_TIMEOUT_SECONDS
    )
    retries = max_retries if max_retries is not None else settings.BUSINESS_TOOL_MAX_RETRIES

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(operation(), timeout=timeout)
        except (TimeoutError, TransientToolError, OSError, ConnectionError) as exc:
            last_error = exc
            logger.warning(
                "TOOL_TRANSIENT_FAILURE tool=%s attempt=%s/%s error=%s",
                tool_name,
                attempt + 1,
                retries + 1,
                type(exc).__name__,
            )
            if attempt < retries:
                await asyncio.sleep(backoff_base_seconds * (2**attempt))

    role_val = getattr(auth_user.role, "value", str(auth_user.role))
    await record_audit_async(
        db,
        actor_user_id=auth_user.id,
        actor_role=role_val,
        action="tool_retries_exhausted_escalated",
        entity_type="tool",
        entity_id=tool_name,
        payload={
            "retries": retries,
            "error_type": type(last_error).__name__ if last_error else "unknown",
        },
    )

    ticket = Ticket(
        customer_id=auth_user.id,
        ticket_type=TicketType.general,
        status=TicketStatus.pending_assignment,
        priority=TicketPriority.medium,
        subject=f"Follow-up needed: {tool_name} failed",
        description=(
            f"Customer request could not be completed automatically after {retries + 1} attempts.\n"
            f"Message: {customer_question[:1000] or 'N/A'}"
        ),
        escalated_at=datetime.now(UTC),
        escalation_reason=EscalationReason.tool_failure,
        ai_summary=(
            f"Tool '{tool_name}' failed ({type(last_error).__name__ if last_error else 'error'}) "
            "after retries; human follow-up required."
        ),
    )
    db.add(ticket)
    await db.flush()
    db.add_all(
        [
            TicketEvent(
                ticket_id=ticket.id,
                event_type=EventType.created,
                actor_type=ActorType.system,
                to_value=TicketStatus.open.value,
            ),
            TicketEvent(
                ticket_id=ticket.id,
                event_type=EventType.escalated,
                actor_type=ActorType.system,
                from_value=TicketStatus.open.value,
                to_value=TicketStatus.pending_assignment.value,
                note=EscalationReason.tool_failure.value,
            ),
        ]
    )
    await db.commit()

    return ToolEscalationFallback(
        escalated=True,
        ticket_id=str(ticket.id),
        escalation_reason=EscalationReason.tool_failure.value,
        message=(
            "I ran into a temporary system issue while checking your request. "
            f"I've created support ticket {ticket.id} so a human team member will follow up with you shortly."
        ),
    )

"""Append-only audit logging helpers for security and business state events."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.audit_log import AuditLog


def build_audit_entry(
    *,
    actor_user_id: uuid.UUID | None,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: dict[str, Any] | None = None,
) -> AuditLog:
    """Construct an AuditLog row without mutating or deleting any prior entries."""
    return AuditLog(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id[:64],
        payload=payload or {},
    )


async def record_audit_async(
    db: AsyncSession,
    *,
    actor_user_id: uuid.UUID | None,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: dict[str, Any] | None = None,
    commit: bool = False,
) -> AuditLog:
    """Append an audit_log entry within an async DB session."""
    entry = build_audit_entry(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        payload=payload,
    )
    db.add(entry)
    if commit:
        await db.commit()
    else:
        await db.flush()
    return entry


def record_audit_sync(
    db: Session,
    *,
    actor_user_id: uuid.UUID | None,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: dict[str, Any] | None = None,
    commit: bool = False,
) -> AuditLog:
    """Append an audit_log entry within a sync DB session."""
    entry = build_audit_entry(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        payload=payload,
    )
    db.add(entry)
    if commit:
        db.commit()
    else:
        db.flush()
    return entry

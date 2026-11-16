"""Customer controls for their saved memories."""

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.api.deps import require_roles
from app.core.roles import Role
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat/memories", tags=["customer memories"])


class CustomerMemoryOut(BaseModel):
    id: str
    memory: str
    categories: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class CustomerMemoryListOut(BaseModel):
    memories: list[CustomerMemoryOut]


class MemoryDeleteOut(BaseModel):
    deleted: bool


def _get_memory_records(user_id: str, *, limit: int) -> list[dict[str, Any]]:
    """Load memories using only the authenticated customer's Mem0 scope."""
    from app.memory.client import get_memory

    response = get_memory().get_all(
        filters={"user_id": user_id},
        top_k=limit,
        show_expired=False,
    )
    records = response.get("results", []) if isinstance(response, dict) else []
    return [record for record in records if isinstance(record, dict)]


def _format_memory(record: dict[str, Any]) -> CustomerMemoryOut | None:
    memory_id = record.get("id")
    memory_text = record.get("memory") or record.get("text")
    if not memory_id or not isinstance(memory_text, str):
        return None

    categories = record.get("categories") or []
    created_at = record.get("created_at")
    updated_at = record.get("updated_at")

    return CustomerMemoryOut(
        id=str(memory_id),
        memory=memory_text,
        categories=[
            str(category)
            for category in categories
            if isinstance(category, str)
        ],
        created_at=str(created_at) if created_at is not None else None,
        updated_at=str(updated_at) if updated_at is not None else None,
    )


def _delete_one_memory(user_id: str, memory_id: str) -> bool:
    """Delete a memory only if it appears in this customer's scoped results."""
    from app.memory.client import get_memory

    memory = get_memory()
    response = memory.get_all(
        filters={"user_id": user_id},
        top_k=1000,
        show_expired=True,
    )
    records = response.get("results", []) if isinstance(response, dict) else []

    belongs_to_customer = any(
        isinstance(record, dict) and str(record.get("id")) == memory_id
        for record in records
    )
    if not belongs_to_customer:
        return False

    memory.delete(memory_id)
    return True


def _delete_all_user_memories(user_id: str) -> None:
    """Delete all Mem0 memories in this customer's scope."""
    from app.memory.client import get_memory

    get_memory().delete_all(user_id=user_id)


@router.get("", response_model=CustomerMemoryListOut)
async def list_customer_memories(
    limit: int = Query(default=100, ge=1, le=100),
    user: User = Depends(require_roles(Role.customer.value)),
):
    try:
        records = await asyncio.to_thread(
            _get_memory_records,
            str(user.id),
            limit=limit,
        )
    except Exception as exc:
        logger.exception("Could not list memories for customer %s", user.id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Memory service is temporarily unavailable",
        ) from exc

    memories = [
        formatted
        for record in records
        if (formatted := _format_memory(record)) is not None
    ]
    return CustomerMemoryListOut(memories=memories)


@router.delete("/{memory_id}", response_model=MemoryDeleteOut)
async def delete_customer_memory(
    memory_id: str,
    user: User = Depends(require_roles(Role.customer.value)),
):
    try:
        deleted = await asyncio.to_thread(
            _delete_one_memory,
            str(user.id),
            memory_id,
        )
    except Exception as exc:
        logger.exception("Could not delete a customer memory")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Memory service is temporarily unavailable",
        ) from exc

    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory not found")

    return MemoryDeleteOut(deleted=True)


@router.delete("", response_model=MemoryDeleteOut)
async def delete_all_customer_memories(
    user: User = Depends(require_roles(Role.customer.value)),
):
    try:
        await asyncio.to_thread(_delete_all_user_memories, str(user.id))
    except Exception as exc:
        logger.exception("Could not delete all memories for customer %s", user.id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Memory service is temporarily unavailable",
        ) from exc

    return MemoryDeleteOut(deleted=True)
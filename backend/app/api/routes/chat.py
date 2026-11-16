"""Customer chat endpoints."""

import asyncio
import logging
from time import perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agents.support_graph import run_support_graph
from app.api.deps import require_roles
from app.core.roles import Role
from app.db.session import get_db
from app.models.chat_message import ChatMessage, MessageRole
from app.models.chat_session import ChatSession, SessionStatus
from app.models.ticket import Ticket
from app.models.user import User
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageOut,
    ChatSessionCreate,
    ChatSessionOut,
    ChatTurnOut,
)
from app.workers.memory_tasks import process_chat_turn_memory

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _retrieve_and_answer(
    question: str,
    customer_id: str,
    conversation_history: list[dict[str, str]],
):
    """Run the LangGraph workflow for retrieval, memory recall, and answering."""
    return run_support_graph(
        question,
        customer_id,
        conversation_history,
    )


@router.post(
    "/sessions",
    response_model=ChatSessionOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_chat_session(
    body: ChatSessionCreate,
    user: User = Depends(require_roles(Role.customer.value)),
    db: AsyncSession = Depends(get_db),
):
    if body.ticket_id is not None:
        ticket = await db.get(Ticket, body.ticket_id)
        if ticket is None or ticket.customer_id != user.id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")

    chat_session = ChatSession(
        customer_id=user.id,
        ticket_id=body.ticket_id,
        status=SessionStatus.active,
    )
    db.add(chat_session)
    await db.commit()
    await db.refresh(chat_session)
    return chat_session


@router.get(
    "/sessions/{session_id}/messages",
    response_model=list[ChatMessageOut],
)
async def list_chat_messages(
    session_id: UUID,
    user: User = Depends(require_roles(Role.customer.value)),
    db: AsyncSession = Depends(get_db),
):
    chat_session = await db.scalar(
        select(ChatSession.id).where(
            ChatSession.id == session_id,
            ChatSession.customer_id == user.id,
        )
    )
    if chat_session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat session not found")

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(
            ChatMessage.created_at.asc(),
            case(
                (ChatMessage.role == MessageRole.user, 0),
                (ChatMessage.role == MessageRole.assistant, 1),
                else_=2,
            ),
            ChatMessage.id.asc(),
        )
        .limit(100)
    )
    return result.scalars().all()


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatTurnOut,
)
async def send_chat_message(
    session_id: UUID,
    body: ChatMessageCreate,
    user: User = Depends(require_roles(Role.customer.value)),
    db: AsyncSession = Depends(get_db),
):
    question = body.content.strip()
    if not question:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Message content must not be blank",
        )

    chat_session = await db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.customer_id == user.id,
        )
    )
    if chat_session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat session not found")
    if chat_session.status != SessionStatus.active:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This chat session is not active",
        )

    history_rows = (
        await db.execute(
            select(ChatMessage.role, ChatMessage.content)
            .where(
                ChatMessage.session_id == session_id,
                ChatMessage.role.in_(
                    [MessageRole.user, MessageRole.assistant]
                ),
            )
            .order_by(
                ChatMessage.created_at.desc(),
                case(
                    (ChatMessage.role == MessageRole.assistant, 0),
                    (ChatMessage.role == MessageRole.user, 1),
                    else_=2,
                ),
                ChatMessage.id.desc(),
            )
            .limit(8)
        )
    ).all()

    conversation_history = [
        {"role": role.value, "content": content}
        for role, content in reversed(history_rows)
    ]

    started = perf_counter()
    try:
        answer = await asyncio.to_thread(
            _retrieve_and_answer,
            question,
            str(user.id),
            conversation_history,
        )
    except Exception as exc:
        logger.exception("Chat graph failed for session %s", session_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The support assistant is temporarily unavailable. Please try again.",
        ) from exc
    latency_ms = round((perf_counter() - started) * 1000)

    # Recheck ownership and status after the model call. Lock the row while
    # saving the completed turn so an escalated session doesn't get an AI reply.
    locked_session = await db.scalar(
        select(ChatSession)
        .where(
            ChatSession.id == session_id,
            ChatSession.customer_id == user.id,
        )
        .with_for_update()
    )
    if locked_session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat session not found")
    if locked_session.status != SessionStatus.active:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This chat session is no longer active",
        )

    user_message = ChatMessage(
        session_id=session_id,
        role=MessageRole.user,
        author_id=user.id,
        content=question,
    )
    assistant_message = ChatMessage(
        session_id=session_id,
        role=MessageRole.assistant,
        author_id=None,
        content=answer.content,
        citations=answer.citations,
        confidence=None,
        model_name=answer.model_name,
        latency_ms=latency_ms,
    )
    db.add_all([user_message, assistant_message])
    await db.commit()
    await db.refresh(user_message)
    await db.refresh(assistant_message)

    try:
        await asyncio.to_thread(
            process_chat_turn_memory.delay,
            str(session_id),
            str(user_message.id),
            str(assistant_message.id),
        )
    except Exception:
        logger.exception(
            "Could not enqueue memory extraction for session %s",
            session_id,
        )

    return ChatTurnOut(
        user_message=user_message,
        assistant_message=assistant_message,
    )
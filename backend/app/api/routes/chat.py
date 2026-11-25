"""Customer chat endpoints."""

import asyncio
import logging
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agents.support_graph import run_support_graph
from app.ai.usage_tracking import capture_model_usage
from app.api.deps import require_roles
from app.core.roles import Role
from app.db.session import get_db
from app.models.chat_message import ChatMessage, MessageRole
from app.models.chat_session import ChatSession, SessionStatus
from app.models.chat_turn_usage import ChatTurnUsage
from app.models.model_usage_event import ModelUsageEvent
from app.models.ticket import EscalationReason, Ticket
from app.models.ticket_event import ActorType
from app.models.user import User
from app.memory.language_preferences import (
    extract_response_language,
    replace_saved_response_language,
)
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageOut,
    ChatSessionCreate,
    ChatSessionOut,
    ChatTurnOut,
)
from app.schemas.ticket import TicketCreate
from app.services.tickets import (
    InvalidTransition,
    create_ticket,
    escalate_ticket,
)
from app.workers.memory_tasks import process_chat_turn_memory


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


async def _retrieve_and_answer(
    question: str,
    customer_id: str,
    conversation_history: list[dict[str, str]],
):
    """Await the async LangGraph workflow."""
    return await run_support_graph(
        question,
        customer_id,
        conversation_history,
    )


async def _create_or_escalate_handoff_ticket(
    db: AsyncSession,
    user: User,
    session_id: UUID,
    linked_ticket_id: UUID | None,
    question: str,
    escalation_reason: str | None,
    ai_summary: str | None,
) -> Ticket:
    """Escalate the linked ticket or create one for the human handoff."""
    reason = EscalationReason(
        escalation_reason or EscalationReason.critic_rejected.value
    )

    fallback_summaries = {
        EscalationReason.critic_rejected: (
            "The assistant could not verify an answer against the support "
            "documents, so human review is needed."
        ),
        EscalationReason.user_requested: (
            "The customer requested a human support representative."
        ),
        EscalationReason.unsupported_action: (
            "The requested action is not supported by the available ticket "
            "tools; human assistance is needed."
        ),
        EscalationReason.sensitive_topic: (
            "The customer raised a sensitive matter requiring human review."
        ),
        EscalationReason.tool_failure: (
            "The support assistant could not route the request; human review "
            "is needed."
        ),
    }
    summary = (ai_summary or "").strip()[:2000] or fallback_summaries[reason]

    if linked_ticket_id is not None:
        try:
            ticket = await escalate_ticket(
                db,
                user,
                linked_ticket_id,
                reason,
                ai_summary=summary,
                actor_type=ActorType.ai,
            )
        except InvalidTransition:
            # A resolved or closed ticket cannot be reopened by this workflow.
            logger.info(
                "Creating a new handoff ticket because linked ticket %s "
                "cannot be escalated",
                linked_ticket_id,
            )
        else:
            if ticket is not None:
                return ticket

    subjects = {
        EscalationReason.critic_rejected: (
            "Support assistant answer requires review"
        ),
        EscalationReason.user_requested: "Customer requested human support",
        EscalationReason.unsupported_action: "Unsupported support request",
        EscalationReason.sensitive_topic: "Sensitive support request",
        EscalationReason.tool_failure: "Support assistant routing failure",
    }
    description = (
        "Customer request requiring human review:\n"
        f"{question.strip()[:6000]}\n\n"
        "AI handoff summary:\n"
        f"{summary}"
    )

    ticket = await create_ticket(
        db,
        user,
        TicketCreate(
            subject=subjects[reason],
            description=description,
        ),
        actor_type=ActorType.ai,
    )

    # Link the new ticket to this chat session. The escalation service commits
    # this association along with the ticket handoff.
    session_row = await db.scalar(
        select(ChatSession)
        .where(
            ChatSession.id == session_id,
            ChatSession.customer_id == user.id,
        )
        .with_for_update()
    )
    if session_row is None:
        raise RuntimeError("Chat session disappeared during human handoff.")

    session_row.ticket_id = ticket.id

    escalated_ticket = await escalate_ticket(
        db,
        user,
        ticket.id,
        reason,
        ai_summary=summary,
        actor_type=ActorType.ai,
    )
    if escalated_ticket is None:
        raise RuntimeError("Could not escalate the new handoff ticket.")

    return escalated_ticket


def _handoff_response(reason: str | None, ticket_id: UUID) -> str:
    """Create a deterministic customer response for the completed handoff."""
    if reason == EscalationReason.critic_rejected.value:
        message = (
            "I couldn't verify a reliable answer from the support documents. "
            "I've sent this to the support team."
        )
    elif reason == EscalationReason.sensitive_topic.value:
        message = "I've sent this sensitive request to the support team for review."
    elif reason == EscalationReason.user_requested.value:
        message = "I've sent your request to the support team for a human response."
    elif reason == EscalationReason.unsupported_action.value:
        message = (
            "I can't complete this request with the available support tools, "
            "so I've sent it to the support team."
        )
    else:
        message = (
            "The assistant couldn't route this request, so I've sent it "
            "to the support team."
        )

    return f"{message} Your ticket number is {ticket_id}."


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

    response_language = extract_response_language(question)
    response_language_saved = False
    if response_language:
        try:
            await asyncio.to_thread(
                replace_saved_response_language,
                str(user.id),
                response_language,
            )
            response_language_saved = True
        except Exception:
            logger.exception(
                "Could not immediately update response language for customer %s",
                user.id,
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

    turn_id = uuid4()
    started = perf_counter()
    with capture_model_usage(user.id, session_id, turn_id) as model_usage:
        try:
            answer = await _retrieve_and_answer(
                question,
                str(user.id),
                conversation_history,
            )
        except Exception as exc:
            logger.exception("Chat graph failed for session %s", session_id)
            db.add(
                ChatTurnUsage(
                    id=turn_id,
                    customer_id=user.id,
                    session_id=session_id,
                    route=None,
                    outcome="failed",
                    latency_ms=round((perf_counter() - started) * 1000),
                )
            )
            if model_usage:
                db.add_all(
                    ModelUsageEvent(**event) for event in model_usage
                )
            try:
                await db.commit()
            except Exception:
                await db.rollback()
                logger.exception(
                    "Could not save usage for failed chat turn %s",
                    turn_id,
                )
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "The support assistant is temporarily unavailable. Please try again.",
            ) from exc
    latency_ms = round((perf_counter() - started) * 1000)

    # Recheck ownership and status after the model call, then lock the session
    # before deciding whether the answer or a human handoff should be saved.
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

    assistant_content = answer.content

    if answer.needs_handoff:
        try:
            ticket = await _create_or_escalate_handoff_ticket(
                db,
                user,
                session_id,
                locked_session.ticket_id,
                question,
                answer.escalation_reason,
                answer.ai_summary,
            )
        except Exception as exc:
            logger.exception(
                "Could not complete human handoff for session %s",
                session_id,
            )
            db.add(
                ChatTurnUsage(
                    id=turn_id,
                    customer_id=user.id,
                    session_id=session_id,
                    route=answer.route,
                    outcome="failed",
                    latency_ms=latency_ms,
                )
            )
            if model_usage:
                db.add_all(
                    ModelUsageEvent(**event) for event in model_usage
                )
            try:
                await db.commit()
            except Exception:
                await db.rollback()
                logger.exception(
                    "Could not save usage for failed handoff turn %s",
                    turn_id,
                )
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "The support team handoff could not be completed. Please try again.",
            ) from exc

        assistant_content = _handoff_response(
            answer.escalation_reason,
            ticket.id,
        )

        # Ticket services commit their changes, so reacquire and recheck the
        # session before saving this chat turn.
        locked_session = await db.scalar(
            select(ChatSession)
            .where(
                ChatSession.id == session_id,
                ChatSession.customer_id == user.id,
            )
            .with_for_update()
        )
        if locked_session is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                "Chat session not found",
            )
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
        content=assistant_content,
        citations=answer.citations,
        confidence=None,
        model_name=answer.model_name,
        latency_ms=latency_ms,
    )
    db.add_all([user_message, assistant_message])
    db.add(
        ChatTurnUsage(
            id=turn_id,
            customer_id=user.id,
            session_id=session_id,
            route=answer.route,
            outcome="handed_off" if answer.needs_handoff else "no_handoff",
            latency_ms=latency_ms,
        )
    )
    if model_usage:
        db.add_all(ModelUsageEvent(**event) for event in model_usage)
    await db.commit()
    await db.refresh(user_message)
    await db.refresh(assistant_message)

    try:
        await asyncio.to_thread(
            process_chat_turn_memory.delay,
            str(session_id),
            str(user_message.id),
            str(assistant_message.id),
            response_language_saved,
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

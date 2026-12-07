"""Customer chat endpoints."""

import asyncio
import logging
import re
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import case, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.agents.support_graph import chat_thread_context, run_support_graph
from app.ai.usage_tracking import (
    capture_model_usage,
    is_transient_provider_error,
    provider_retry_after_seconds,
)
from app.api.deps import require_roles
from app.core.roles import Role
from app.db.session import get_db
from app.memory.language_preferences import (
    extract_response_language,
    replace_saved_response_language,
)
from app.models.chat_message import ChatMessage, MessageRole
from app.models.chat_session import ChatSession, SessionStatus
from app.models.chat_turn_usage import ChatTurnUsage
from app.models.model_usage_event import ModelUsageEvent
from app.models.ticket import EscalationReason, Ticket
from app.models.ticket_event import ActorType
from app.models.user import User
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
from app.workers.memory_tasks import (
    _EXPLICIT_MEMORY_REQUEST,
    _RESPONSE_STYLE_PREFERENCE,
    _SENSITIVE_CONTENT,
    MAX_MEMORY_MESSAGE_CHARS,
    process_chat_turn_memory,
)

_LANGUAGE_PREFERENCE_STATEMENT = re.compile(
    r"^\s*(?:the\s+)?user\s+prefers?\s+(?:that\s+)?"
    r"(?:replies?|answers?|responses?)\s+"
    r"(?:be\s+provided\s+in|are\s+provided\s+in|be\s+in|are\s+in)\s+"
    r"(?P<language>english|french|chinese)\b",
    re.IGNORECASE,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _provider_unavailable_exception(error: Exception) -> HTTPException:
    headers = None
    if is_transient_provider_error(error):
        retry_after = provider_retry_after_seconds(error)
        if retry_after is not None:
            headers = {"Retry-After": str(retry_after)}
    return HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "The support assistant is temporarily unavailable. Please try again.",
        headers=headers,
    )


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


def _save_explicit_memory(customer_id: str, content: str) -> None:
    """Persist an explicitly requested customer memory."""
    from app.memory.client import get_memory

    get_memory().add(
        [{"role": "user", "content": content}],
        user_id=customer_id,
        metadata={"source": "support_chat"},
        infer=False,
    )


def _memory_saved_response(language: str | None) -> str:
    """Return a short confirmation, using the newly selected language."""
    normalized = (language or "").strip().casefold()
    if normalized in {"french", "français", "fr"}:
        return "C’est noté. Je vous répondrai en français à partir de maintenant."
    if normalized in {"chinese", "中文", "zh"}:
        return "好的，我记住了。今后我会用中文回复。"
    if normalized in {"english", "en"}:
        return "Got it. I’ll reply in English from now on."
    return "Got it. I’ve saved that to memory."


async def _persist_memory_turn(
    db: AsyncSession,
    session_id: UUID,
    user: User,
    question: str,
    assistant_content: str,
    turn_id: UUID,
    latency_ms: int,
) -> ChatTurnOut:
    """Store a deterministic memory confirmation as a normal chat turn."""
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
        citations=[],
        confidence=None,
        model_name="deterministic-memory",
        latency_ms=latency_ms,
    )
    db.add_all([user_message, assistant_message])
    db.add(
        ChatTurnUsage(
            id=turn_id,
            customer_id=user.id,
            session_id=session_id,
            route="memory_preference",
            outcome="no_handoff",
            latency_ms=latency_ms,
        )
    )
    await db.commit()
    await db.refresh(user_message)
    await db.refresh(assistant_message)
    return ChatTurnOut(
        user_message=user_message,
        assistant_message=assistant_message,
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
        EscalationReason.clarification_limit: (
            "The customer order remained ambiguous after two clarifications; "
            "human review is needed."
        ),
        EscalationReason.policy_dispute: (
            "The customer disputed an automated policy eligibility result "
            "and requested manual review."
        ),
        EscalationReason.prompt_injection: (
            "Suspected prompt injection or policy bypass attempt flagged for "
            "human review."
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
        EscalationReason.clarification_limit: "Order clarification needed",
        EscalationReason.policy_dispute: "Policy dispute review",
        EscalationReason.prompt_injection: "Security review: policy bypass attempt",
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
    elif reason == EscalationReason.policy_dispute.value:
        message = "I've escalated your policy exception request to our support team for review."
    elif reason == EscalationReason.clarification_limit.value:
        message = "I couldn't confirm the exact order, so I've sent this to our support team to assist."
    elif reason == EscalationReason.prompt_injection.value:
        message = (
            "I cannot bypass support policies or process unauthorized overrides. "
            "I've sent this request to our support team for review."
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
    if response_language is None:
        language_match = _LANGUAGE_PREFERENCE_STATEMENT.match(question)
        if language_match is not None:
            response_language = language_match.group("language").title()
    is_explicit_memory_request = bool(
        _EXPLICIT_MEMORY_REQUEST.match(question)
    )
    is_response_style_preference = bool(
        _RESPONSE_STYLE_PREFERENCE.match(question)
        and not question.rstrip().endswith("?")
    )

    if (
        response_language
        or is_explicit_memory_request
        or is_response_style_preference
    ):
        turn_id = uuid4()
        started = perf_counter()

        if len(question) > MAX_MEMORY_MESSAGE_CHARS:
            assistant_content = (
                "I couldn't save that memory because the message is too long."
            )
        elif _SENSITIVE_CONTENT.search(question):
            assistant_content = (
                "I couldn't save that because it contains sensitive information."
            )
        else:
            try:
                if response_language:
                    await asyncio.to_thread(
                        replace_saved_response_language,
                        str(user.id),
                        response_language,
                    )
                else:
                    await asyncio.to_thread(
                        _save_explicit_memory,
                        str(user.id),
                        question,
                    )
                assistant_content = _memory_saved_response(response_language)
            except Exception:
                logger.exception(
                    "Could not save customer memory for customer %s",
                    user.id,
                )
                assistant_content = (
                    "I couldn't save that memory. Please try again."
                )

        latency_ms = round((perf_counter() - started) * 1000)
        return await _persist_memory_turn(
            db,
            session_id,
            user,
            question,
            assistant_content,
            turn_id,
            latency_ms,
        )

    response_language_saved = False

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
            with chat_thread_context(str(session_id)):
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
            raise _provider_unavailable_exception(exc) from exc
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
        existing_ticket_id = getattr(answer, "handoff_ticket_id", None)
        if existing_ticket_id:
            if locked_session.ticket_id is None:
                locked_session.ticket_id = UUID(str(existing_ticket_id))
            assistant_content = answer.content
        else:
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
    elif (
        getattr(answer, "pending_action_id", None)
        and getattr(answer, "handoff_ticket_id", None)
        and locked_session.ticket_id is None
    ):
        locked_session.ticket_id = UUID(str(answer.handoff_ticket_id))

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

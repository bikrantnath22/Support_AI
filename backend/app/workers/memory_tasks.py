"""Background Mem0 extraction for completed customer chat turns."""

import logging
import re
import uuid

from sqlalchemy import select

from app.db.sync_session import SyncSessionLocal
from app.models.chat_message import ChatMessage, MessageRole
from app.models.chat_session import ChatSession
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

MAX_MEMORY_MESSAGE_CHARS = 800

_SENSITIVE_CONTENT = re.compile(
    r"\b(?:password|passcode|credentials|one[- ]time\s+(?:password|code)|otp|pin|"
    r"ssn|social\s+security|passport|tax\s+id|credit\s+card|debit\s+card|"
    r"cvv|cvc|bank\s+account|routing\s+number|api\s+key|access\s+token|secret\s+key)\b"
    r"|(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
    r"|(?<!\d)(?:\d[ -]?){13,19}(?!\d)"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)",
    re.IGNORECASE,
)

_EXPLICIT_MEMORY_REQUEST = re.compile(
    r"^\s*(?:(?:please\s+)?(?:remember|save|store)\b"
    r"|(?:please\s+)?keep\s+(?:this|that|it)\s+in\s+mind\b"
    r"|when\s+i\s+ask\s+[\"'“‘][^\"'”’]{1,100}[\"'”’]"
    r"\s*[,;:]?\s*(?:then\s+)?(?:reply|respond|answer)\s+exactly\s+"
    r"[\"'“‘][^\"'”’]{1,200}[\"'”’])",
    re.IGNORECASE,
)


_RESPONSE_STYLE_PREFERENCE = re.compile(
    r"^\s*(?:(?:please\s+)?remember(?:\s+that)?\s+)?"
    r"(?:"
    r"i\s+(?:prefer|want|like)\s+"
    r"(?:(?:my\s+)?(?:answers?|responses?|replies?)\s+to\s+be\s+)?"
    r"(?:concise|brief|short|simple|detailed|direct)"
    r"(?:answers?|responses?|replies?)?"
    r"|"
    r"please\s+(?:keep|make)\s+(?:your\s+)?"
    r"(?:answers?|responses?|replies?)\s+"
    r"(?:concise|brief|short|simple|detailed|direct)"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)


def _caused_by_http_413(error: BaseException) -> bool:
    """Check whether a wrapped provider error is a request-size/token-limit 413."""
    current: BaseException | None = error
    while current is not None:
        if getattr(current, "status_code", None) == 413:
            return True
        current = current.__cause__
    return False


def _caused_by_json_validation_failure(error: BaseException) -> bool:
    """Check whether a wrapped provider error is Groq's JSON validation failure."""
    current: BaseException | None = error
    while current is not None:
        details = f"{current!s} {getattr(current, 'body', '')!r}".lower()
        if (
            "json_validate_failed" in details
            or "failed to validate json" in details
        ):
            return True
        current = current.__cause__
    return False


@celery_app.task(bind=True, name="memory.process_chat_turn", max_retries=3)
def process_chat_turn_memory(
    self,
    session_id: str,
    user_message_id: str,
    assistant_message_id: str,
    response_language_saved: bool = False,
) -> str:
    """Save explicitly requested memories and support-chat preferences."""
    try:
        session_uuid = uuid.UUID(session_id)
        user_uuid = uuid.UUID(user_message_id)
        assistant_uuid = uuid.UUID(assistant_message_id)
    except (TypeError, ValueError):
        logger.warning("Skipping memory extraction because a supplied ID is invalid.")
        return "skipped: invalid ID"

    try:
        with SyncSessionLocal() as session:
            chat_session = session.get(ChatSession, session_uuid)
            if chat_session is None:
                logger.info(
                    "Skipping memory extraction for missing session %s.",
                    session_id,
                )
                return "skipped: session not found"

            user_message = session.execute(
                select(ChatMessage).where(
                    ChatMessage.id == user_uuid,
                    ChatMessage.session_id == session_uuid,
                    ChatMessage.role == MessageRole.user,
                )
            ).scalar_one_or_none()

            assistant_reply_exists = session.execute(
                select(ChatMessage.id).where(
                    ChatMessage.id == assistant_uuid,
                    ChatMessage.session_id == session_uuid,
                    ChatMessage.role == MessageRole.assistant,
                )
            ).scalar_one_or_none()

            if user_message is None or assistant_reply_exists is None:
                logger.info(
                    "Skipping incomplete or mismatched chat turn for session %s.",
                    session_id,
                )
                return "skipped: completed turn not found"

            # Resolve tenant scope from the database, never from a task argument.
            customer_id = str(chat_session.customer_id)
            customer_text = user_message.content.strip()

        if not customer_text:
            return "skipped: empty customer message"

        if len(customer_text) > MAX_MEMORY_MESSAGE_CHARS:
            logger.info("Skipping long customer message for session %s.", session_id)
            return "skipped: message too long"

        if _SENSITIVE_CONTENT.search(customer_text):
            logger.info("Skipping sensitive customer message for session %s.", session_id)
            return "skipped: sensitive content"

        # Only customer-authored text is considered.
        from app.memory.client import get_memory
        from app.memory.language_preferences import (
            extract_response_language,
            replace_saved_response_language,
            strip_response_language_directives,
        )

        memory = get_memory()
        response_language = extract_response_language(customer_text)
        memory_text = customer_text

        # Language preferences are handled by the dedicated helper.
        if response_language:
            if not response_language_saved:
                replace_saved_response_language(
                    customer_id,
                    response_language,
                    memory=memory,
                )
            memory_text = strip_response_language_directives(customer_text)

        if not memory_text:
            logger.info(
                "Processed response-language preference for session %s.",
                session_id,
            )
            return "stored"

        # Save explicit memory requests and support-chat response-style preferences.
        is_explicit_memory_request = bool(
            _EXPLICIT_MEMORY_REQUEST.match(customer_text)
        )
        is_response_style_preference = bool(
            _RESPONSE_STYLE_PREFERENCE.match(memory_text)
            and not memory_text.rstrip().endswith("?")
        )

        if not (is_explicit_memory_request or is_response_style_preference):
            logger.info(
                "Skipping memory that is not an explicit request or response preference "
                "for session %s.",
                session_id,
            )
            return "skipped: not a response preference"

        memory.add(
            [{"role": "user", "content": memory_text}],
            user_id=customer_id,
            metadata={"source": "support_chat"},
            infer=False,
        )

    except Exception as exc:
        if _caused_by_http_413(exc):
            logger.warning(
                "Skipping memory extraction for session %s because the Groq token limit was exceeded.",
                session_id,
            )
            return "skipped: Groq token limit"

        if _caused_by_json_validation_failure(exc):
            logger.warning(
                "Skipping memory extraction for session %s because Groq returned invalid JSON.",
                session_id,
            )
            return "skipped: Groq JSON validation failure"

        logger.exception("Memory extraction failed for session %s.", session_id)
        raise self.retry(
            exc=exc,
            countdown=min(30 * 2**self.request.retries, 600),
        )

    logger.info("Processed response-style preference for session %s.", session_id)
    return "stored"

"""Parse and persist customer reply-language preferences."""

from __future__ import annotations

import re
from typing import Any


_LANGUAGE_ALIASES = {
    "english": "English",
    "french": "French",
    "français": "French",
    "francais": "French",
    "chinese": "Chinese",
    "mandarin": "Chinese",
    "mandarin chinese": "Chinese",
    "simplified chinese": "Chinese",
    "traditional chinese": "Chinese",
    "中文": "Chinese",
    "普通话": "Chinese",
    "spanish": "Spanish",
    "german": "German",
    "italian": "Italian",
    "portuguese": "Portuguese",
    "japanese": "Japanese",
    "korean": "Korean",
    "arabic": "Arabic",
    "hindi": "Hindi",
    "bengali": "Bengali",
    "russian": "Russian",
    "dutch": "Dutch",
    "polish": "Polish",
    "turkish": "Turkish",
    "vietnamese": "Vietnamese",
}
_LANGUAGE_PATTERN = "|".join(
    re.escape(alias)
    for alias in sorted(_LANGUAGE_ALIASES, key=len, reverse=True)
)
_LANGUAGE_DIRECTIVES = (
    re.compile(
        rf"\b(?:from\s+now\s+on[, :]*\s*)?"
        rf"(?:please\s+|could\s+you\s+(?:please\s+)?)?"
        rf"(?:reply|respond|answer|write|speak)\s+(?:to\s+me\s+)?"
        rf"in\s+(?P<language>{_LANGUAGE_PATTERN})\b"
        rf"(?:\s+(?:from\s+now\s+on|going\s+forward))?",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:please\s+)?(?:use|switch|change)\s+(?:to\s+)?"
        rf"(?P<language>{_LANGUAGE_PATTERN})\s+"
        rf"(?:for\s+(?:all\s+)?future\s+"
        rf"(?:replies|responses|answers|messages)|from\s+now\s+on)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:my\s+)?preferred\s+(?:reply\s+)?language\s+is\s+"
        rf"(?P<language>{_LANGUAGE_PATTERN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bI\s+(?:prefer|would\s+like|want)\s+(?:you\s+to\s+)?"
        rf"(?:reply|respond|answer|write|speak)\s+(?:to\s+me\s+)?"
        rf"in\s+(?P<language>{_LANGUAGE_PATTERN})\b",
        re.IGNORECASE,
    ),
)
_SAVED_LANGUAGE_PREFERENCE = re.compile(
    rf"\b(?:prefer|prefers|preferred|preference)\b.{{0,100}}?"
    rf"\b(?:reply|replies|response|responses|answer|answers|language|"
    rf"communicat\w*)\b.{{0,50}}?"
    rf"\b(?:in|is|be\s+provided\s+in)\s+"
    rf"(?P<language>{_LANGUAGE_PATTERN})\b",
    re.IGNORECASE,
)
_SAVED_LANGUAGE_PREFERENCE_REVERSED = re.compile(
    rf"\b(?:prefer|prefers|preferred|preference)\b.{{0,50}}?"
    rf"(?P<language>{_LANGUAGE_PATTERN})\b.{{0,30}}?"
    rf"\b(?:reply|replies|response|responses|answer|answers)\b",
    re.IGNORECASE,
)


def _canonical_language(value: str) -> str | None:
    return _LANGUAGE_ALIASES.get(value.casefold())


def extract_response_language(text: str) -> str | None:
    """Return an explicit reply-language request or saved preference."""
    if not isinstance(text, str) or not text.strip():
        return None

    for pattern in _LANGUAGE_DIRECTIVES:
        match = pattern.search(text)
        if match:
            return _canonical_language(match.group("language"))

    for pattern in (
        _SAVED_LANGUAGE_PREFERENCE,
        _SAVED_LANGUAGE_PREFERENCE_REVERSED,
    ):
        match = pattern.search(text)
        if match:
            return _canonical_language(match.group("language"))

    return None


def strip_response_language_directives(text: str) -> str:
    """Remove language instructions while preserving the rest of a message."""
    remaining = text
    for pattern in _LANGUAGE_DIRECTIVES:
        remaining = pattern.sub(" ", remaining)

    remaining = re.sub(r"^[\s\W_]+|[\s\W_]+$", "", remaining)
    return re.sub(r"\s+", " ", remaining).strip()


def is_response_language_preference_only(text: str) -> bool:
    """Return whether a message only changes the customer's reply language."""
    return bool(
        extract_response_language(text)
        and not strip_response_language_directives(text)
    )


def resolve_response_language(
    question: str,
    conversation_history: list[dict[str, str]] | None,
    customer_context: list[str] | None,
) -> str | None:
    """Prefer the newest user instruction, then the saved customer preference."""
    language = extract_response_language(question)
    if language:
        return language

    for item in reversed(conversation_history or []):
        if item.get("role") != "user":
            continue
        language = extract_response_language(item.get("content", ""))
        if language:
            return language

    for preference in customer_context or []:
        language = extract_response_language(preference)
        if language:
            return language

    return None


def preference_acknowledgement(language: str) -> str:
    """Return a short acknowledgement for a standalone preference update."""
    canonical = _canonical_language(language) or language
    if canonical == "French":
        return "Compris. Je répondrai en français à partir de maintenant."
    if canonical == "Chinese":
        return "明白了。从现在起我会用中文回复。"
    return f"Understood. I’ll reply in {canonical} from now on."


def _is_saved_language_preference(text: str) -> bool:
    has_preference_marker = re.search(
        r"\b(?:prefer|prefers|preferred|preference)\b",
        text,
        re.IGNORECASE,
    )
    has_reply_marker = re.search(
        r"\b(?:reply|replies|response|responses|answer|answers|language|"
        r"communicat\w*)\b",
        text,
        re.IGNORECASE,
    )
    return bool(
        has_preference_marker
        and has_reply_marker
        and extract_response_language(text)
    )


def replace_saved_response_language(
    user_id: str,
    language: str,
    *,
    memory: Any | None = None,
) -> None:
    """Replace only this customer's saved response-language memory."""
    canonical = _canonical_language(language)
    if canonical is None:
        raise ValueError("Unsupported response language.")

    if memory is None:
        from app.memory.client import get_memory

        memory = get_memory()

    response = memory.get_all(
        filters={"user_id": user_id},
        top_k=1000,
        show_expired=True,
    )
    records = response.get("results", []) if isinstance(response, dict) else []
    for record in records:
        if not isinstance(record, dict):
            continue
        memory_id = record.get("id")
        text = record.get("memory") or record.get("text")
        if memory_id and isinstance(text, str) and _is_saved_language_preference(text):
            memory.delete(str(memory_id))

    memory.add(
        [{"role": "user", "content": f"User prefers that replies be provided in {canonical}."}],
        user_id=user_id,
        metadata={"source": "support_chat", "preference_type": "response_language"},
        infer=False,
    )

"""Best-effort redaction of common identifiers before model requests."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any


_EMAIL = re.compile(
    r"(?<![\w.+-])[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}(?![\w-])"
)
_US_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_US_PHONE = re.compile(
    r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})"
    r"[ .-]\d{3}[ .-]\d{4}(?!\w)"
)
_INTERNATIONAL_PHONE = re.compile(r"(?<!\w)\+\d[\d\s().-]{7,}\d(?!\w)")
_PAYMENT_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_LABELED_SECRET = re.compile(
    r"(?i)\b(password|passcode|one[- ]time\s+(?:password|code)|otp|pin|"
    r"api\s+key|access\s+token|secret\s+key)\s*(?:is|:|=)\s*([^\s,;]+)"
)
_COMMON_API_KEY = re.compile(
    r"\b(?:gsk|sk|pk|ghp|gho|github_pat|xox[baprs])_?[A-Za-z0-9_-]{20,}\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _local_pii_tools():
    """Build the local name and address recognizer once per process."""
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig

    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()
    analyzer = AnalyzerEngine(
        nlp_engine=nlp_engine,
        supported_languages=["en"],
    )

    street_pattern = Pattern(
        name="us_street_address",
        regex=(
            r"\b\d{1,6}\s+"
            r"(?:[A-Za-z0-9.'#-]+\s+){0,5}"
            r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|"
            r"Lane|Ln\.?|Drive|Dr\.?|Court|Ct\.?|Circle|Cir\.?|Way|Highway|Hwy\.?)"
            r"\b"
            r"(?:,\s*[A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,2})?"
            r"(?:,\s*[A-Z]{2})?"
            r"(?:\s+\d{5}(?:-\d{4})?)?"
        ),
        score=0.65,
    )
    address_recognizer = PatternRecognizer(
        supported_entity="US_ADDRESS",
        patterns=[street_pattern],
        context=["address", "home", "mailing", "live", "reside"],
    )
    analyzer.registry.add_recognizer(address_recognizer)

    anonymizer = AnonymizerEngine()
    operators = {
        "PERSON": OperatorConfig("replace", {"new_value": "[PERSON]"}),
        "US_ADDRESS": OperatorConfig("replace", {"new_value": "[ADDRESS]"}),
    }
    return analyzer, anonymizer, operators


def _redact_names_and_addresses(text: str) -> str:
    if not text:
        return text

    analyzer, anonymizer, operators = _local_pii_tools()
    findings = analyzer.analyze(
        text=text,
        entities=["PERSON", "US_ADDRESS"],
        language="en",
        score_threshold=0.55,
    )
    if not findings:
        return text

    return anonymizer.anonymize(
        text=text,
        analyzer_results=findings,
        operators=operators,
    ).text


def _is_luhn_valid(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False

    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact_pii(text: str) -> str:
    """Redact common identifiers, English person names, and US street addresses."""
    if not text:
        return text

    redacted = _EMAIL.sub("[EMAIL]", text)
    redacted = _US_SSN.sub("[SSN]", redacted)
    redacted = _US_PHONE.sub("[PHONE]", redacted)
    redacted = _INTERNATIONAL_PHONE.sub("[PHONE]", redacted)
    redacted = _PAYMENT_CARD.sub(
        lambda match: "[PAYMENT_CARD]"
        if _is_luhn_valid(match.group(0))
        else match.group(0),
        redacted,
    )
    redacted = _BEARER_TOKEN.sub("Bearer [TOKEN]", redacted)
    redacted = _LABELED_SECRET.sub(r"\1: [REDACTED]", redacted)
    redacted = _COMMON_API_KEY.sub("[API_KEY]", redacted)
    return _redact_names_and_addresses(redacted)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value


def redact_chat_request(request_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Copy and redact non-system message content sent to a chat provider."""
    messages = request_kwargs.get("messages")
    if not isinstance(messages, list):
        return request_kwargs

    redacted_messages: list[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            redacted_messages.append(_redact_value(message))
            continue

        role = message.get("role")
        redacted_message = {
            key: value if role == "system" and key == "content"
            else _redact_value(value)
            for key, value in message.items()
        }
        redacted_messages.append(redacted_message)

    redacted_request = dict(request_kwargs)
    redacted_request["messages"] = redacted_messages
    return redacted_request

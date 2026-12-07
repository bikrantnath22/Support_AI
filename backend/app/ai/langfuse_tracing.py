"""Optional Langfuse setup for safely tracing support chat runs."""

from __future__ import annotations

import logging
import re
import sys
from functools import lru_cache
from typing import Any

from langfuse import Langfuse
from langfuse.types import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanPatch,
)

from app.ai.pii_redaction import redact_pii
from app.core.config import settings

logger = logging.getLogger(__name__)

_UUID_PATTERN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def _redact_trace_text(value: str) -> str:
    if sys.is_finalizing():
        return "[REDACTED]"
    try:
        return _UUID_PATTERN.sub("[ID]", redact_pii(value))
    except Exception:
        # Drop the text if local PII detection fails; never export it unmasked.
        return "[REDACTED]"


def _mask_otel_spans(
    *, params: MaskOtelSpansParams
) -> MaskOtelSpansResult | None:
    patches: dict[Any, OtelSpanPatch] = {}

    for identifier, span in params.spans.items():
        replacements: dict[str, Any] = {}
        for attribute, value in span.attributes.items():
            if isinstance(value, str):
                masked_value = _redact_trace_text(value)
                if masked_value != value:
                    replacements[attribute] = masked_value
            elif isinstance(value, (list, tuple)) and all(
                isinstance(item, str) for item in value
            ):
                masked_values = tuple(_redact_trace_text(item) for item in value)
                if masked_values != value:
                    replacements[attribute] = masked_values

        if replacements:
            patches[identifier] = OtelSpanPatch(set_attributes=replacements)

    if not patches:
        return None
    return MaskOtelSpansResult(span_patches=patches)


@lru_cache(maxsize=1)
def get_langfuse_client() -> Langfuse | None:
    """Create the SDK client only when both project keys are configured."""
    if settings.LANGFUSE_PUBLIC_KEY is None or settings.LANGFUSE_SECRET_KEY is None:
        return None

    try:
        return Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY.get_secret_value(),
            secret_key=settings.LANGFUSE_SECRET_KEY.get_secret_value(),
            base_url=settings.LANGFUSE_BASE_URL,
            environment=settings.ENVIRONMENT,
            mask_otel_spans=_mask_otel_spans,
        )
    except Exception:
        logger.warning(
            "Langfuse initialization failed; tracing is disabled.",
            exc_info=True,
        )
        return None


def get_langfuse_callback_handler():
    """Return a LangGraph callback when tracing is configured."""
    if get_langfuse_client() is None:
        return None

    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception:
        logger.warning(
            "Langfuse callback setup failed; tracing is disabled.",
            exc_info=True,
        )
        return None


def record_tool_span(
    tool_name: str,
    *,
    latency_ms: int,
    action_type: str | None = None,
    outcome: str | None = None,
    escalation_reason: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
) -> None:
    """Record a Langfuse/OTel span per business tool call when tracing is active."""
    client = get_langfuse_client()
    if client is None:
        return

    metadata: dict[str, Any] = {
        "latency_ms": latency_ms,
        "tool_name": tool_name,
    }
    if action_type is not None:
        metadata["action_type"] = action_type
    if outcome is not None:
        metadata["outcome"] = outcome
    if escalation_reason is not None:
        metadata["escalation_reason"] = escalation_reason
    if cost_usd is not None:
        metadata["cost_usd"] = cost_usd

    usage = {
        k: v
        for k, v in (("input", input_tokens), ("output", output_tokens))
        if v is not None
    }
    try:
        span = client.start_observation(
            name=f"tool.{tool_name}",
            as_type="span",
            metadata=_redact_value_dict(metadata),
        )
        update_kwargs: dict[str, Any] = {"metadata": _redact_value_dict(metadata)}
        if usage:
            update_kwargs["usage_details"] = usage
        span.update(**update_kwargs)
        span.end()
    except Exception:
        logger.debug("Could not record Langfuse tool span.", exc_info=True)


def _redact_value_dict(data: dict[str, Any]) -> dict[str, Any]:
    return {
        k: _redact_trace_text(v) if isinstance(v, str) else v
        for k, v in data.items()
    }

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
from math import ceil, isfinite
from time import perf_counter
from typing import Any, Iterator
from uuid import UUID

from groq import APIConnectionError, APIStatusError

from app.ai.pii_redaction import redact_chat_request


logger = logging.getLogger(__name__)


@dataclass
class UsageCapture:
    customer_id: UUID
    session_id: UUID
    turn_id: UUID
    events: list[dict[str, Any]] = field(default_factory=list)


_current_capture: ContextVar[UsageCapture | None] = ContextVar(
    "supportai_model_usage_capture",
    default=None,
)

_TRANSIENT_PROVIDER_STATUS_CODES = frozenset({408, 409, 429})
_MAX_RETRY_AFTER_SECONDS = 24 * 60 * 60


def is_transient_provider_error(error: BaseException) -> bool:
    """Identify provider failures that may clear after a short wait."""
    if isinstance(error, APIConnectionError):
        return True
    if isinstance(error, APIStatusError):
        return (
            error.status_code in _TRANSIENT_PROVIDER_STATUS_CODES
            or error.status_code >= 500
        )
    return False


def provider_retry_after_seconds(error: BaseException) -> int | None:
    """Return a bounded Retry-After delay supplied by the provider, if any."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    retry_after_ms = headers.get("retry-after-ms")
    if retry_after_ms is not None:
        try:
            delay = float(retry_after_ms) / 1000
        except (TypeError, ValueError):
            delay = None
        if delay is not None:
            return _retry_delay_header_value(delay)

    retry_after = headers.get("retry-after")
    if retry_after is None:
        return None
    try:
        delay = float(retry_after)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(retry_after)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return _retry_delay_header_value(delay)


def _retry_delay_header_value(delay: float) -> int | None:
    if (
        not isfinite(delay)
        or delay < 0
        or delay > _MAX_RETRY_AFTER_SECONDS
    ):
        return None
    return max(1, ceil(delay))


@contextmanager
def capture_model_usage(
    customer_id: UUID,
    session_id: UUID,
    turn_id: UUID,
) -> Iterator[list[dict[str, Any]]]:
    capture = UsageCapture(
        customer_id=customer_id,
        session_id=session_id,
        turn_id=turn_id,
    )
    token = _current_capture.set(capture)

    try:
        yield capture.events
    finally:
        _current_capture.reset(token)


def _token_value(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def model_usage_capture_active() -> bool:
    """Whether this call belongs to a customer chat turn."""
    return _current_capture.get() is not None


def _start_langfuse_generation(agent_name: str, model_name: str):
    try:
        from app.ai.langfuse_tracing import get_langfuse_client

        client = get_langfuse_client()
        if client is None:
            return None
        return client.start_observation(
            name=f"groq.{agent_name}",
            as_type="generation",
            model=model_name,
            metadata={"provider": "groq", "agent": agent_name},
        )
    except Exception:
        logger.debug("Could not start Langfuse generation span.", exc_info=True)
        return None


def _finish_langfuse_generation(
    observation: Any,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
    latency_ms: int,
    error_type: str | None = None,
) -> None:
    if observation is None:
        return

    usage = {
        name: value
        for name, value in (
            ("input", input_tokens),
            ("output", output_tokens),
            ("total", total_tokens),
        )
        if value is not None
    }
    metadata: dict[str, Any] = {"latency_ms": latency_ms}
    if error_type is not None:
        metadata["error_type"] = error_type

    try:
        update: dict[str, Any] = {"metadata": metadata}
        if usage:
            update["usage_details"] = usage
        if error_type is not None:
            update["level"] = "ERROR"
            update["status_message"] = error_type
        observation.update(**update)
    except Exception:
        logger.debug("Could not update Langfuse generation span.", exc_info=True)
    finally:
        try:
            observation.end()
        except Exception:
            logger.debug("Could not finish Langfuse generation span.", exc_info=True)


def tracked_chat_completion(
    agent_name: str,
    client: Any,
    **request_kwargs: Any,
) -> Any:
    """Call Groq and record usage for the current chat request, if one exists."""
    request_kwargs = redact_chat_request(request_kwargs)
    capture = _current_capture.get()
    if capture is None:
        return client.chat.completions.create(**request_kwargs)

    started = perf_counter()
    model_name = str(request_kwargs.get("model") or "unknown")
    langfuse_generation = _start_langfuse_generation(agent_name, model_name)

    try:
        response = client.chat.completions.create(**request_kwargs)
    except Exception as exc:
        latency_ms = round((perf_counter() - started) * 1000)
        capture.events.append(
            {
                "customer_id": capture.customer_id,
                "session_id": capture.session_id,
                "turn_id": capture.turn_id,
                "provider": "groq",
                "model_name": model_name,
                "agent_name": agent_name,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "usage_available": False,
                "latency_ms": latency_ms,
                "success": False,
                "error_type": type(exc).__name__,
            }
        )
        _finish_langfuse_generation(
            langfuse_generation,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            latency_ms=latency_ms,
            error_type=type(exc).__name__,
        )
        raise

    usage = getattr(response, "usage", None)
    input_tokens = _token_value(getattr(usage, "prompt_tokens", None))
    output_tokens = _token_value(getattr(usage, "completion_tokens", None))
    total_tokens = _token_value(getattr(usage, "total_tokens", None))

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    latency_ms = round((perf_counter() - started) * 1000)
    capture.events.append(
        {
            "customer_id": capture.customer_id,
            "session_id": capture.session_id,
            "turn_id": capture.turn_id,
            "provider": "groq",
            "model_name": model_name,
            "agent_name": agent_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "usage_available": (
                input_tokens is not None and output_tokens is not None
            ),
            "latency_ms": latency_ms,
            "success": True,
            "error_type": None,
        }
    )
    _finish_langfuse_generation(
        langfuse_generation,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )

    return response

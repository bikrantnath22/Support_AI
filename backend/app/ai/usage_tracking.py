from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Iterator
from uuid import UUID

from app.ai.pii_redaction import redact_chat_request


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

    try:
        response = client.chat.completions.create(**request_kwargs)
    except Exception as exc:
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
                "latency_ms": round((perf_counter() - started) * 1000),
                "success": False,
                "error_type": type(exc).__name__,
            }
        )
        raise

    usage = getattr(response, "usage", None)
    input_tokens = _token_value(getattr(usage, "prompt_tokens", None))
    output_tokens = _token_value(getattr(usage, "completion_tokens", None))
    total_tokens = _token_value(getattr(usage, "total_tokens", None))

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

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
            "latency_ms": round((perf_counter() - started) * 1000),
            "success": True,
            "error_type": None,
        }
    )

    return response

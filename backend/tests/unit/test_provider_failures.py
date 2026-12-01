import httpx
import pytest
from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from app.ai.agents import router, support_graph
from app.ai.usage_tracking import (
    is_transient_provider_error,
    provider_retry_after_seconds,
)
from app.ai.answering import GroundedAnswer
from app.api.routes import chat


def _status_error(status_code: int, headers: dict[str, str] | None = None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(
        status_code,
        headers=headers or {},
        request=request,
    )
    if status_code == 429:
        return RateLimitError("Rate limit reached", response=response, body={})
    return APIStatusError("Provider request failed", response=response, body={})


@pytest.mark.parametrize("status_code", [408, 409, 429, 500, 503])
def test_transient_provider_status_errors_are_classified(status_code):
    assert is_transient_provider_error(_status_error(status_code)) is True


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_permanent_provider_status_errors_are_not_retried(status_code):
    assert is_transient_provider_error(_status_error(status_code)) is False


def test_provider_connection_and_timeout_errors_are_transient():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    assert is_transient_provider_error(APIConnectionError(request=request)) is True
    assert is_transient_provider_error(APITimeoutError(request=request)) is True


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1250"}, 2),
        ({"retry-after": "2.1"}, 3),
        ({"retry-after": "not-a-delay"}, None),
        ({}, None),
    ],
)
def test_provider_retry_after_is_parsed_and_bounded(headers, expected):
    assert provider_retry_after_seconds(_status_error(429, headers)) == expected


def test_router_propagates_transient_provider_failures(monkeypatch):
    error = _status_error(429, {"retry-after-ms": "900"})
    monkeypatch.setattr(router, "_client", lambda: object())

    def fail_completion(*args, **kwargs):
        raise error

    monkeypatch.setattr(router, "tracked_chat_completion", fail_completion)

    with pytest.raises(RateLimitError):
        router.classify_message("What is the refund policy?")


def test_critic_propagates_transient_provider_failures(monkeypatch):
    error = _status_error(429)

    def fail_critique(*args, **kwargs):
        raise error

    def run_inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(support_graph, "critique_grounded_answer", fail_critique)
    monkeypatch.setattr(support_graph.asyncio, "to_thread", run_inline)

    with pytest.raises(RateLimitError):
        support_graph.critique_answer(
            {
                "question": "What does the policy say?",
                "answer": GroundedAnswer(
                    content="A grounded response [S1]",
                    citations=[{"reference": "S1"}],
                    model_name="test-model",
                ),
                "chunks": [],
                "answer_attempt": 1,
            }
        ).send(None)


def test_chat_service_unavailable_response_includes_retry_after():
    response_error = chat._provider_unavailable_exception(
        _status_error(429, {"retry-after-ms": "1500"})
    )

    assert response_error.status_code == 503
    assert response_error.headers == {"Retry-After": "2"}


def test_chat_service_unavailable_response_omits_retry_after_for_permanent_error():
    response_error = chat._provider_unavailable_exception(
        _status_error(400)
    )

    assert response_error.status_code == 503
    assert response_error.headers is None

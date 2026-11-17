"""Deterministic SupportAI graph trajectory tests."""

from uuid import uuid4

import pytest

from app.ai.agents import support_graph
from app.ai.agents.critic_agent import CriticVerdict
from app.ai.answering import ABSTENTION_MESSAGE, GroundedAnswer
from app.ai.retrieval.hybrid import RetrievedChunk


@pytest.fixture
def fresh_graph(monkeypatch):
    """Clear the cached compiled graph around each monkeypatched test."""
    support_graph._compiled_graph.cache_clear()
    yield
    support_graph._compiled_graph.cache_clear()


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        id=uuid4(),
        document_id=uuid4(),
        score=1.0,
        filename="policy.pdf",
        page_number=1,
        heading="Support policy",
        content="A test policy excerpt used only by this graph test.",
    )


def make_answer(content: str = "A grounded test answer.") -> GroundedAnswer:
    return GroundedAnswer(
        content=content,
        citations=[],
        model_name="test-answer-model",
    )


def install_base_nodes(
    monkeypatch,
    events: list[str],
    *,
    route: str,
    route_reason: str = "test_route",
) -> None:
    """Replace memory and Router nodes so tests make no external calls."""

    async def fake_load_memory(state):
        events.append("memory")
        return {"customer_context": []}

    async def fake_route(state):
        events.append("router")

        if route == "sensitive":
            handoff_reason = "sensitive_topic"
        elif route == "human" and route_reason == "explicit_request":
            handoff_reason = "user_requested"
        elif route == "human" and route_reason == "router_unavailable":
            handoff_reason = "none"
        elif route == "human":
            handoff_reason = "unsupported_action"
        else:
            handoff_reason = "none"

        return {
            "route": route,
            "route_reason": route_reason,
            "route_handoff_reason": handoff_reason,
            "route_handoff_summary": "",
        }

    monkeypatch.setattr(
        support_graph,
        "load_customer_memory",
        fake_load_memory,
    )
    monkeypatch.setattr(
        support_graph,
        "route_message",
        fake_route,
    )


def install_knowledge_base_prefix(
    monkeypatch,
    events: list[str],
    chunks: list[RetrievedChunk],
) -> None:
    """Replace the memory, Router, rewrite, and retrieval steps."""

    install_base_nodes(
        monkeypatch,
        events,
        route="knowledge_base",
    )

    async def fake_rewrite(state):
        events.append("rewrite")
        return {"retrieval_question": "standalone test question"}

    async def fake_retrieve(state):
        events.append("retrieve")
        assert state["retrieval_question"] == "standalone test question"
        return {"chunks": chunks}

    monkeypatch.setattr(
        support_graph,
        "rewrite_question",
        fake_rewrite,
    )
    monkeypatch.setattr(
        support_graph,
        "retrieve_evidence",
        fake_retrieve,
    )


@pytest.mark.asyncio
async def test_knowledge_base_path_generates_and_accepts_answer(
    fresh_graph,
    monkeypatch,
):
    events: list[str] = []
    chunks = [make_chunk()]
    install_knowledge_base_prefix(monkeypatch, events, chunks)

    async def fake_generate_answer(state):
        events.append("answer")
        return {
            "answer": make_answer(),
            "answer_attempt": state.get("answer_attempt", 0) + 1,
        }

    async def fake_critique_answer(state):
        events.append("critic")
        return {
            "critic_verdict": CriticVerdict(
                supported=True,
                feedback="The answer is supported.",
                handoff_summary="",
            ),
            "critic_feedback": "The answer is supported.",
            "handoff_summary": "",
        }

    monkeypatch.setattr(
        support_graph,
        "generate_answer",
        fake_generate_answer,
    )
    monkeypatch.setattr(
        support_graph,
        "critique_answer",
        fake_critique_answer,
    )

    result = await support_graph.run_support_graph(
        "What does the policy say?",
        "test-customer",
    )

    assert events == [
        "memory",
        "router",
        "rewrite",
        "retrieve",
        "answer",
        "critic",
    ]
    assert result.content == "A grounded test answer."
    assert result.needs_handoff is False


@pytest.mark.asyncio
async def test_no_retrieved_evidence_abstains_without_answer_or_critic(
    fresh_graph,
    monkeypatch,
):
    events: list[str] = []
    install_knowledge_base_prefix(monkeypatch, events, [])

    original_abstain = support_graph.abstain

    def tracked_abstain(state):
        events.append("abstain")
        return original_abstain(state)

    monkeypatch.setattr(
        support_graph,
        "abstain",
        tracked_abstain,
    )

    result = await support_graph.run_support_graph(
        "What does an unrelated document say?",
        "test-customer",
    )

    assert events == [
        "memory",
        "router",
        "rewrite",
        "retrieve",
        "abstain",
    ]
    assert result.content == ABSTENTION_MESSAGE
    assert result.citations == []
    assert result.needs_handoff is False


@pytest.mark.asyncio
async def test_critic_rejection_retries_once_then_accepts(
    fresh_graph,
    monkeypatch,
):
    events: list[str] = []
    install_knowledge_base_prefix(monkeypatch, events, [make_chunk()])

    async def fake_generate_answer(state):
        attempt = state.get("answer_attempt", 0) + 1
        events.append(f"answer_{attempt}")
        return {
            "answer": make_answer(f"Draft attempt {attempt}."),
            "answer_attempt": attempt,
        }

    async def fake_critique_answer(state):
        attempt = state["answer_attempt"]
        events.append(f"critic_{attempt}")

        supported = attempt == 2
        feedback = (
            "The revised answer is supported."
            if supported
            else "Add the required evidence."
        )
        return {
            "critic_verdict": CriticVerdict(
                supported=supported,
                feedback=feedback,
                handoff_summary="",
            ),
            "critic_feedback": feedback,
            "handoff_summary": "",
        }

    monkeypatch.setattr(
        support_graph,
        "generate_answer",
        fake_generate_answer,
    )
    monkeypatch.setattr(
        support_graph,
        "critique_answer",
        fake_critique_answer,
    )

    result = await support_graph.run_support_graph(
        "What does the policy say?",
        "test-customer",
    )

    assert events == [
        "memory",
        "router",
        "rewrite",
        "retrieve",
        "answer_1",
        "critic_1",
        "answer_2",
        "critic_2",
    ]
    assert result.content == "Draft attempt 2."
    assert result.needs_handoff is False


@pytest.mark.asyncio
async def test_two_critic_rejections_return_handoff(
    fresh_graph,
    monkeypatch,
):
    events: list[str] = []
    install_knowledge_base_prefix(monkeypatch, events, [make_chunk()])

    async def fake_generate_answer(state):
        attempt = state.get("answer_attempt", 0) + 1
        events.append(f"answer_{attempt}")
        return {
            "answer": make_answer(f"Unsupported draft {attempt}."),
            "answer_attempt": attempt,
        }

    async def fake_critique_answer(state):
        attempt = state["answer_attempt"]
        events.append(f"critic_{attempt}")
        feedback = "The draft is not supported by the source."
        return {
            "critic_verdict": CriticVerdict(
                supported=False,
                feedback=feedback,
                handoff_summary="A reviewer should verify the answer.",
            ),
            "critic_feedback": feedback,
            "handoff_summary": "A reviewer should verify the answer.",
        }

    original_prepare_handoff = support_graph.prepare_handoff

    def tracked_prepare_handoff(state):
        events.append("prepare_handoff")
        return original_prepare_handoff(state)

    monkeypatch.setattr(
        support_graph,
        "generate_answer",
        fake_generate_answer,
    )
    monkeypatch.setattr(
        support_graph,
        "critique_answer",
        fake_critique_answer,
    )
    monkeypatch.setattr(
        support_graph,
        "prepare_handoff",
        tracked_prepare_handoff,
    )

    result = await support_graph.run_support_graph(
        "What does the policy say?",
        "test-customer",
    )

    assert events == [
        "memory",
        "router",
        "rewrite",
        "retrieve",
        "answer_1",
        "critic_1",
        "answer_2",
        "critic_2",
        "prepare_handoff",
    ]
    assert result.needs_handoff is True
    assert result.escalation_reason == "critic_rejected"
    assert result.citations == []
    assert result.model_name == "deterministic-critic-handoff"


@pytest.mark.asyncio
async def test_account_tool_route_uses_tool_agent(
    fresh_graph,
    monkeypatch,
):
    events: list[str] = []
    install_base_nodes(
        monkeypatch,
        events,
        route="account_tool",
    )

    async def fake_tool_agent(state):
        events.append("tool")
        assert state["customer_id"] == "test-customer"
        return {"answer": make_answer("Your test ticket is open.")}

    monkeypatch.setattr(
        support_graph,
        "run_tool_agent",
        fake_tool_agent,
    )

    result = await support_graph.run_support_graph(
        "List my support tickets.",
        "test-customer",
    )

    assert events == ["memory", "router", "tool"]
    assert result.content == "Your test ticket is open."
    assert result.needs_handoff is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "route_reason", "expected_reason", "needs_handoff"),
    [
        ("human", "explicit_request", "user_requested", True),
        ("human", "router_unavailable", "tool_failure", True),
        ("sensitive", "sensitive_request", "sensitive_topic", True),
        ("off_topic", "not_supported", None, False),
    ],
)
async def test_non_knowledge_routes_end_deterministically(
    fresh_graph,
    monkeypatch,
    route,
    route_reason,
    expected_reason,
    needs_handoff,
):
    events: list[str] = []
    install_base_nodes(
        monkeypatch,
        events,
        route=route,
        route_reason=route_reason,
    )

    original_handler = support_graph.handle_non_kb_route

    def tracked_handler(state):
        events.append("handle_non_kb")
        return original_handler(state)

    monkeypatch.setattr(
        support_graph,
        "handle_non_kb_route",
        tracked_handler,
    )

    result = await support_graph.run_support_graph(
        "Test route handling.",
        "test-customer",
    )

    assert events == ["memory", "router", "handle_non_kb"]
    assert result.needs_handoff is needs_handoff
    assert result.escalation_reason == expected_reason
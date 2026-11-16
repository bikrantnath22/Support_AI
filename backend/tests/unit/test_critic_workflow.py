import pytest

from app.ai.agents.critic_agent import CriticVerdict
from app.ai.agents import support_graph
from app.ai.answering import GroundedAnswer


def test_critic_accepts_supported_answer():
    state = {
        "answer_attempt": 1,
        "critic_verdict": CriticVerdict(
            supported=True,
            feedback="",
            handoff_summary="",
        ),
    }

    assert support_graph.route_after_critique(state) == "accept"


@pytest.mark.parametrize(
    ("attempt", "expected_route"),
    [(1, "retry"), (2, "handoff")],
)
def test_critic_rejection_retries_once_then_hands_off(attempt, expected_route):
    state = {
        "answer_attempt": attempt,
        "critic_verdict": CriticVerdict(
            supported=False,
            feedback="The date is not supported by the cited passage.",
            handoff_summary="The answer needs human review.",
        ),
    }

    assert support_graph.route_after_critique(state) == expected_route


@pytest.mark.asyncio
async def test_answer_retry_receives_critic_feedback(monkeypatch):
    received = {}

    def fake_generate(question, chunks, **kwargs):
        received["question"] = question
        received["chunks"] = chunks
        received.update(kwargs)
        return GroundedAnswer(
            content="Revised answer [S1]",
            citations=[{"reference": "S1"}],
            model_name="test-model",
        )

    monkeypatch.setattr(
        support_graph,
        "generate_grounded_answer",
        fake_generate,
    )

    result = await support_graph.generate_answer(
        {
            "question": "When does the increase take effect?",
            "chunks": [],
            "answer_attempt": 1,
            "critic_feedback": "Use the July 1 date supported by source S1.",
        }
    )

    assert result["answer_attempt"] == 2
    assert received["critic_feedback"] == (
        "Use the July 1 date supported by source S1."
    )


def test_handoff_discards_draft_and_marks_critic_rejection():
    result = support_graph.prepare_handoff(
        {
            "handoff_summary": "The answer could not be verified.",
        }
    )

    assert result["needs_handoff"] is True
    assert result["escalation_reason"] == "critic_rejected"
    assert result["answer"].citations == []
    assert "support team" in result["answer"].content
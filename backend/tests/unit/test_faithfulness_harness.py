from app.ai.agents.critic_agent import CriticVerdict
from app.ai.answering import GroundedAnswer
from app.evaluation import run_agent_harness
from app.evaluation.faithfulness_scoring import (
    FaithfulnessVerdict,
    RequiredClaimAssessment,
)


def _case() -> dict:
    return {
        "case_id": "faithfulness-retry-test",
        "agent": "faithfulness",
        "input": {
            "question": "When does the increase take effect?",
            "provided_evidence": [
                {
                    "source": "policy.pdf",
                    "page": 22,
                    "content": "Approved increases take effect July 1.",
                }
            ],
        },
        "expected": {
            "expected_behavior": "answer",
            "required_claims": ["The increase takes effect July 1."],
            "forbidden_claims": [],
            "expected_citations": [],
            "citation_required": False,
        },
    }


def test_faithfulness_scores_revised_answer_after_critic_retry(monkeypatch):
    drafts = iter(
        [
            GroundedAnswer(
                content="The increase takes effect immediately. [S1]",
                citations=[
                    {"reference": "S1", "source": "policy.pdf", "page": 22}
                ],
                model_name="test-model",
            ),
            GroundedAnswer(
                content="The increase takes effect July 1. [S1]",
                citations=[
                    {"reference": "S1", "source": "policy.pdf", "page": 22}
                ],
                model_name="test-model",
            ),
        ]
    )
    feedback_received: list[str | None] = []
    critic_verdicts = iter(
        [
            CriticVerdict(
                supported=False,
                feedback="The effective date is not stated correctly.",
                handoff_summary="The date needs correction.",
            ),
            CriticVerdict(
                supported=True,
                feedback="",
                handoff_summary="",
            ),
        ]
    )
    scored_answers: list[str] = []

    def fake_generate(question, chunks, *, critic_feedback=None):
        feedback_received.append(critic_feedback)
        return next(drafts)

    def fake_critic(question, answer, chunks):
        return next(critic_verdicts)

    def fake_judge(*, question, answer, **kwargs):
        scored_answers.append(answer.content)
        return FaithfulnessVerdict(
            material_claims=[],
            required_claims=[
                RequiredClaimAssessment(
                    claim_index=0,
                    status="present_supported",
                    evidence_refs=["S1"],
                    reason="The evidence states July 1.",
                )
            ],
            forbidden_claims_found=[],
            expected_behavior_match=True,
            behavior_reason="The answer gives the supported effective date.",
            summary="The final answer is supported.",
        )

    monkeypatch.setattr(
        run_agent_harness, "generate_grounded_answer", fake_generate
    )
    monkeypatch.setattr(
        run_agent_harness, "critique_grounded_answer", fake_critic
    )
    monkeypatch.setattr(run_agent_harness, "judge_faithfulness", fake_judge)

    result = run_agent_harness.evaluate_case(_case(), 1, {})

    assert "error" not in result
    assert feedback_received == [
        None,
        "The effective date is not stated correctly.",
    ]
    assert scored_answers == ["The increase takes effect July 1. [S1]"]
    assert result["actual"]["content"] == scored_answers[0]
    assert result["actual"]["evaluation_stage"] == "final_after_critic_review"
    assert [item["critic_supported"] for item in result["critic_attempts"]] == [
        False,
        True,
    ]
    assert result["faithfulness_score"]["faithful"] is True


def test_faithfulness_scores_handoff_after_two_critic_rejections(monkeypatch):
    draft = GroundedAnswer(
        content="An unsupported date. [S1]",
        citations=[{"reference": "S1", "source": "policy.pdf", "page": 22}],
        model_name="test-model",
    )

    monkeypatch.setattr(
        run_agent_harness,
        "generate_grounded_answer",
        lambda *args, **kwargs: draft,
    )
    monkeypatch.setattr(
        run_agent_harness,
        "critique_grounded_answer",
        lambda *args: CriticVerdict(
            supported=False,
            feedback="The date is unsupported.",
            handoff_summary="The date needs human review.",
        ),
    )

    def judge_should_not_run(**kwargs):
        raise AssertionError("A critic handoff should not be scored as an answer.")

    monkeypatch.setattr(
        run_agent_harness, "judge_faithfulness", judge_should_not_run
    )

    result = run_agent_harness.evaluate_case(_case(), 1, {})

    assert "error" not in result
    assert result["actual"]["critic_handoff"] is True
    assert result["actual"]["model_name"] == "deterministic-critic-handoff"
    assert len(result["critic_attempts"]) == 2
    assert result["faithfulness_score"]["behavior_match"] is False
    assert result["faithfulness_score"]["required_claims_supported"] == 0
    assert result["faithfulness_score"]["faithful"] is False

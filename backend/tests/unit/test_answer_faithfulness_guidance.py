import json
from types import SimpleNamespace
from uuid import uuid4

from app.ai import answering
from app.ai.agents import critic_agent
from app.ai.answering import ABSTENTION_MESSAGE, GroundedAnswer
from app.ai.retrieval.hybrid import RetrievedChunk


def _chunk(content: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=uuid4(),
        document_id=uuid4(),
        score=1.0,
        filename="policy.pdf",
        page_number=22,
        heading=None,
        content=content,
    )


def test_answer_retry_prompt_preserves_supported_facts(monkeypatch):
    captured = {}

    def fake_completion(agent, client, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="The increase takes effect July 1. [S1]"
                    ),
                    finish_reason="stop",
                )
            ]
        )

    monkeypatch.setattr(answering, "_client", lambda: object())
    monkeypatch.setattr(answering, "tracked_chat_completion", fake_completion)

    answer = answering.generate_grounded_answer(
        "When does the increase take effect?",
        [_chunk("The increase takes effect July 1.")],
        critic_feedback="Remove the unsupported claim about an immediate increase.",
    )

    messages = captured["messages"]
    instructions = messages[0]["content"]
    request = json.loads(messages[-1]["content"])

    assert answer.content == "The increase takes effect July 1. [S1]"
    assert "keep every supported fact and its citation" in instructions
    assert "do not replace an otherwise useful answer" in instructions
    assert "delete the whole extension" in instructions
    assert request["critic_feedback"].startswith("Remove the unsupported claim")


def test_critic_retry_abstention_uses_exact_supported_password_instruction(
    monkeypatch,
):
    def fake_completion(agent, client, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=ABSTENTION_MESSAGE),
                    finish_reason="stop",
                )
            ]
        )

    monkeypatch.setattr(answering, "_client", lambda: object())
    monkeypatch.setattr(answering, "tracked_chat_completion", fake_completion)

    answer = answering.generate_grounded_answer(
        "I forgot my credentials and cannot sign in.",
        [_chunk("Use the Forgot password link on the login page.")],
        critic_feedback=(
            "Remove the unsupported claim that the link guides recovery."
        ),
    )

    assert answer.content == (
        "Use the Forgot password link on the login page. [S1]"
    )
    assert answer.citations[0]["reference"] == "S1"


def test_critic_prompt_accepts_limited_answers_and_checks_exact_wording(
    monkeypatch,
):
    captured = {}

    def fake_completion(agent, client, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "supported": True,
                                "feedback": "",
                                "handoff_summary": "",
                            }
                        )
                    )
                )
            ]
        )

    source = _chunk(
        "Approved refunds are returned to the original payment method "
        "within 5 to 7 business days."
    )
    answer = GroundedAnswer(
        content=(
            "Approved refunds are returned to the original payment method "
            "within 5 to 7 business days. The policy does not say how to "
            "submit a request. [S1]"
        ),
        citations=[{"reference": "S1"}],
        model_name="test-model",
    )

    monkeypatch.setattr(critic_agent, "_client", lambda: object())
    monkeypatch.setattr(
        critic_agent,
        "tracked_chat_completion",
        fake_completion,
    )

    verdict = critic_agent.critique_grounded_answer(
        "How do I get my money back?",
        answer,
        [source],
    )

    instructions = captured["messages"][0]["content"]

    assert verdict.supported is True
    assert "compare it with the exact draft" in instructions
    assert "Accept that limited answer" in instructions
    assert "not as a claim about every possible procedure" in instructions
    assert (
        "Do not reject it only because the source lacks the submission procedure"
        in instructions
    )

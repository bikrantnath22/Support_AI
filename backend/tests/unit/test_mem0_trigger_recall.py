import pytest

from app.ai.agents.support_graph import (
    _MEMORY_RECALL_QUESTION,
    _memory_recall_answer,
)
from app.workers.memory_tasks import _EXPLICIT_MEMORY_REQUEST


@pytest.mark.parametrize(
    ("question", "memory", "expected"),
    [
        (
            "What should you reply when I ask ‘MEM0-FR-731’?",
            "When I ask ‘MEM0-FR-731’, reply exactly ‘La mémoire fonctionne’",
            "La mémoire fonctionne",
        ),
        (
            'What should you reply when I ask “MEM0-FR-731”?',
            'Please remember this: when I ask “MEM0-FR-731”, '
            'reply exactly “La mémoire fonctionne.”',
            "La mémoire fonctionne.",
        ),
        (
            "What should you reply when I ask 'MEM0-FR-731'?",
            "When I ask 'MEM0-FR-731', reply exactly 'La mémoire fonctionne'",
            "La mémoire fonctionne",
        ),
    ],
)
def test_trigger_recall_returns_only_saved_reply(question, memory, expected):
    assert _MEMORY_RECALL_QUESTION.match(question)
    assert _memory_recall_answer(question, [memory]) == expected


def test_trigger_recall_does_not_dump_unmatched_memory():
    question = "What should you reply when I ask ‘MEM0-FR-731’?"

    assert _memory_recall_answer(
        question,
        ["A different trigger has a different saved response."],
    ) == "I couldn't find a saved reply for that phrase."


def test_trigger_reply_instruction_is_an_explicit_memory_request():
    assert _EXPLICIT_MEMORY_REQUEST.match(
        "When I ask ‘MEM0-FR-731’, reply exactly ‘La mémoire fonctionne’"
    )

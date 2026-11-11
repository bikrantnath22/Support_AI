import json

import pytest
from pydantic import ValidationError

from app.core.config import ROOT_DIR
from app.evaluation.corpus import CorpusSection, load_corpus, normalize
from app.evaluation.dataset import (
    CATEGORY_BEHAVIOR,
    DatasetError,
    GoldQuestion,
    check_against_corpus,
    load_dataset,
)

DATASET = ROOT_DIR / "evaluation" / "datasets" / "kb-v1.jsonl"


def record(**overrides) -> dict:
    base = {
        "id": "q001",
        "question": "What is the refund window?",
        "category": "direct",
        "expected_behavior": "answer",
        "gold": [{"file": "refunds.md", "quote": "Refunds are available within 30 days of purchase."}],
        "reference_answer": "30 days.",
    }
    base.update(overrides)
    return base


def question(**overrides) -> GoldQuestion:
    return GoldQuestion.model_validate(record(**overrides))


def section(file, text, page=None, heading=None) -> CorpusSection:
    return CorpusSection(file, page, heading, text, normalize(text))


CORPUS = {
    "refunds.md": [
        section(
            "refunds.md",
            "# Refund Policy\n\nRefunds are available within 30 days of purchase for annual plans.",
            heading="Refund Policy",
        )
    ],
    "manual.pdf": [
        section("manual.pdf", "Employees can't carry over more than 80 hours of leave.", page=3),
        section("manual.pdf", "Other text that appears on page four.", page=4),
    ],
}


# ---------- normalize ----------


def test_normalize_ignores_case_spacing_and_fancy_quotes():
    assert normalize("  The Employee\u2019s\n  \u201cPlan\u201d \u2014 ok ") == 'the employee\'s "plan" - ok'


# ---------- the question schema ----------


def test_valid_answer_question():
    q = question()
    assert q.id == "q001"
    assert q.gold[0].page is None


def test_valid_abstain_and_escalate_questions():
    abstain = question(
        id="q002", question="Do you offer student discounts?", category="unanswerable",
        expected_behavior="abstain", gold=[], reference_answer=None,
    )
    escalate = question(
        id="q003", question="I want to talk to a real person.", category="needs_human",
        expected_behavior="escalate", gold=[], reference_answer=None,
    )
    assert abstain.gold == [] and escalate.gold == []


def test_category_must_match_behavior():
    with pytest.raises(ValidationError, match="must have expected_behavior 'abstain'"):
        question(category="unanswerable")


def test_answer_questions_need_evidence_and_a_reference():
    with pytest.raises(ValidationError, match="at least one gold"):
        question(gold=[])
    with pytest.raises(ValidationError, match="reference_answer"):
        question(reference_answer=None)


def test_abstain_and_escalate_questions_have_no_gold():
    with pytest.raises(ValidationError, match="no gold evidence"):
        question(category="needs_human", expected_behavior="escalate")


def test_multi_evidence_needs_two_pieces():
    with pytest.raises(ValidationError, match="at least two"):
        question(category="multi_evidence")
    second = {"file": "refunds.md", "quote": "Monthly plans can be cancelled at any time."}
    assert len(question(category="multi_evidence", gold=record()["gold"] + [second]).gold) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "question-1"},
        {"question": "Hi"},
        {"gold": [{"file": "refunds.md", "quote": "too short"}]},
        {"unexpected_field": 1},
    ],
)
def test_bad_fields_are_rejected(overrides):
    with pytest.raises(ValidationError):
        GoldQuestion.model_validate(record(**overrides))


# ---------- loading ----------


def test_load_dataset_collects_every_problem(tmp_path):
    lines = [
        json.dumps(record()),
        "{not json",
        json.dumps(record(id="q002", category="nonsense")),
        json.dumps(record(id="q001", question="A different question entirely")),
        json.dumps(record(id="q003")),  # same question text as q001
    ]
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(DatasetError) as caught:
        load_dataset(path)
    problems = caught.value.problems
    assert any(p.startswith("line 2") for p in problems)
    assert any(p.startswith("line 3") and "category" in p for p in problems)
    assert any(p.startswith("line 4") and "duplicate id" in p for p in problems)
    assert any(p.startswith("line 5") and "duplicate question" in p for p in problems)


def test_load_dataset_reads_a_valid_file_and_skips_blank_lines(tmp_path):
    path = tmp_path / "ok.jsonl"
    path.write_text(
        json.dumps(record()) + "\n\n" + json.dumps(record(id="q002", question="A second question")) + "\n",
        encoding="utf-8",
    )
    assert [q.id for q in load_dataset(path)] == ["q001", "q002"]


def test_load_corpus_parses_supported_files_only(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\nSome policy text that is long enough to keep.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Plain text file with enough words to be kept.", encoding="utf-8")
    (tmp_path / "c.png").write_bytes(b"\x89PNG")
    (tmp_path / "folder").mkdir()

    corpus = load_corpus(tmp_path)
    assert list(corpus) == ["a.md", "b.txt"]
    assert corpus["a.md"][0].heading == "Title"
    assert "some policy text" in corpus["a.md"][0].normalized


# ---------- checking quotes against the corpus ----------


def test_quote_found_in_a_markdown_section():
    q = question(gold=[{"file": "refunds.md", "quote": "Refunds are available within 30 days of purchase"}])
    assert check_against_corpus([q], CORPUS) == ([], [])


def test_quote_check_tolerates_quotes_and_line_breaks():
    q = question(
        gold=[{"file": "manual.pdf", "page": 3, "quote": "Employees can\u2019t carry over more than\n80 hours of leave."}]
    )
    assert check_against_corpus([q], CORPUS) == ([], [])


def test_quote_that_is_not_there_is_an_error():
    q = question(gold=[{"file": "refunds.md", "quote": "Refunds are available within 60 days of purchase"}])
    errors, _ = check_against_corpus([q], CORPUS)
    assert len(errors) == 1 and "not found" in errors[0]


def test_unknown_file_is_an_error():
    q = question(gold=[{"file": "ghost.md", "quote": "Refunds are available within 30 days of purchase"}])
    errors, _ = check_against_corpus([q], CORPUS)
    assert len(errors) == 1 and "not in the corpus" in errors[0]


def test_paged_files_require_a_page():
    q = question(gold=[{"file": "manual.pdf", "quote": "Employees can't carry over more than 80 hours"}])
    errors, _ = check_against_corpus([q], CORPUS)
    assert len(errors) == 1 and "needs a page" in errors[0]


def test_unpaged_files_reject_a_page():
    q = question(gold=[{"file": "refunds.md", "page": 2, "quote": "Refunds are available within 30 days of purchase"}])
    errors, _ = check_against_corpus([q], CORPUS)
    assert len(errors) == 1 and "no pages" in errors[0]


def test_quote_on_the_wrong_page_is_an_error():
    q = question(gold=[{"file": "manual.pdf", "page": 4, "quote": "Employees can't carry over more than 80 hours"}])
    errors, _ = check_against_corpus([q], CORPUS)
    assert len(errors) == 1 and "not found" in errors[0]


# ---------- the real dataset ----------
DATASETS = sorted((ROOT_DIR / "evaluation" / "datasets").glob("*.jsonl"))

@pytest.mark.parametrize("path", DATASETS, ids=lambda p: p.name)
def test_committed_dataset_is_valid(path):
    questions = load_dataset(path)
    errors, _ = check_against_corpus(questions, load_corpus())
    errors = [e for e in errors if "is not in the corpus" not in e]  # a large PDF may be kept out of git
    assert errors == []


@pytest.mark.parametrize("path", DATASETS, ids=lambda p: p.name)
def test_committed_dataset_covers_every_category(path):
    questions = load_dataset(path)
    assert len(questions) >= 30
    assert {q.category for q in questions} == set(CATEGORY_BEHAVIOR)
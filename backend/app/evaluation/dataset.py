"""The golden dataset: questions with known correct answers and known evidence.

Evidence is a short quote plus the file (and page, for paged files), never a chunk id.
Chunk ids change with every chunking experiment. Quotes do not.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.evaluation.corpus import CorpusSection, normalize

Category = Literal[
    "direct",
    "paraphrase",
    "detail",
    "distractor",
    "multi_evidence",
    "unanswerable",
    "off_topic",
    "needs_human",
]
Behavior = Literal["answer", "abstain", "escalate"]

CATEGORY_BEHAVIOR: dict[str, str] = {
    "direct": "answer",
    "paraphrase": "answer",
    "detail": "answer",
    "distractor": "answer",
    "multi_evidence": "answer",
    "unanswerable": "abstain",
    "off_topic": "abstain",
    "needs_human": "escalate",
}

MIN_QUOTE_CHARS = 25  # shorter quotes match too many places to prove anything


class GoldEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    quote: str = Field(min_length=MIN_QUOTE_CHARS)
    page: int | None = Field(default=None, ge=1)  # required for paged files (PDF), not for others


class GoldQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^q\d{3,}$")
    question: str = Field(min_length=5)
    category: Category
    expected_behavior: Behavior
    gold: list[GoldEvidence] = []
    reference_answer: str | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _check_consistency(self) -> "GoldQuestion":
        expected = CATEGORY_BEHAVIOR[self.category]
        if self.expected_behavior != expected:
            raise ValueError(
                f"category '{self.category}' must have expected_behavior '{expected}'"
            )
        if self.expected_behavior == "answer":
            if not self.gold:
                raise ValueError("questions that should be answered need at least one gold evidence")
            if not self.reference_answer:
                raise ValueError("questions that should be answered need a reference_answer")
            if self.category == "multi_evidence" and len(self.gold) < 2:
                raise ValueError("multi_evidence questions need at least two gold evidences")
        elif self.gold:
            raise ValueError("questions that should not be answered must have no gold evidence")
        return self


class DatasetError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


def load_dataset(path: Path) -> list[GoldQuestion]:
    """Read a JSONL file (one question per line). Reports every problem at once, with line numbers."""
    questions: list[GoldQuestion] = []
    problems: list[str] = []
    first_id_line: dict[str, int] = {}
    first_question_id: dict[str, str] = {}

    with path.open("r", encoding="utf-8-sig") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = GoldQuestion.model_validate_json(line)
            except ValidationError as e:
                for err in e.errors():
                    where = ".".join(str(part) for part in err["loc"])
                    prefix = f"{where}: " if where else ""
                    problems.append(f"line {number}: {prefix}{err['msg']}")
                continue

            if item.id in first_id_line:
                problems.append(
                    f"line {number}: duplicate id {item.id} "
                    f"(first used on line {first_id_line[item.id]})"
                )
            key = normalize(item.question)
            if key in first_question_id:
                problems.append(
                    f"line {number}: duplicate question (same as {first_question_id[key]})"
                )
            first_id_line.setdefault(item.id, number)
            first_question_id.setdefault(key, item.id)
            questions.append(item)

    if problems:
        raise DatasetError(problems)
    return questions


def check_against_corpus(
    questions: list[GoldQuestion], corpus: dict[str, list[CorpusSection]]
) -> tuple[list[str], list[str]]:
    """Check that every gold quote exists where the dataset says it does. Returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    for q in questions:
        for g in q.gold:
            sections = corpus.get(g.file)
            if sections is None:
                errors.append(f"{q.id}: file '{g.file}' is not in the corpus")
                continue
            paged = any(s.page is not None for s in sections)
            if paged and g.page is None:
                errors.append(f"{q.id}: '{g.file}' has pages, so the gold evidence needs a page number")
                continue
            if not paged and g.page is not None:
                errors.append(f"{q.id}: '{g.file}' has no pages, so remove the page number")
                continue

            needle = normalize(g.quote)
            matches = [
                s
                for s in sections
                if needle in s.normalized and (g.page is None or s.page == g.page)
            ]
            where = f"'{g.file}' page {g.page}" if g.page is not None else f"'{g.file}'"
            if not matches:
                errors.append(f"{q.id}: quote not found in {where}: {g.quote[:60]!r}")
            elif len(matches) > 1:
                warnings.append(
                    f"{q.id}: quote appears in {len(matches)} sections of {where}; "
                    "the first one counts"
                )
    return errors, warnings
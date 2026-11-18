"""Score a retriever against the golden dataset (retrieval only: no LLM involved).

Pure logic, no database and no model: chunks and the retriever are passed in, so the same code
scores today's vector search and, later, hybrid search with reranking.
"""

import statistics
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.evaluation import metrics
from app.evaluation.corpus import normalize
from app.evaluation.dataset import GoldEvidence, GoldQuestion

DEPTH = 10  # every retriever is asked for at least this many results
HIT_KS = (1, 3, 5, 10)
METRIC_NAMES = (
    [f"hit@{k}" for k in HIT_KS]
    + ["precision@5", "precision@10"]
    + ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
)
MIN_PARTIAL_CHARS = 20
PREVIEW_CHARS = 90
TOP_SHOWN = 10
BEHAVIORS = ("answer", "abstain", "escalate")


@dataclass(frozen=True)
class ChunkRecord:
    id: uuid.UUID
    file: str
    page: int | None
    heading: str | None
    text: str
    normalized: str


def make_chunk(
    id: uuid.UUID,
    file: str,
    page: int | None,
    heading: str | None,
    text: str,
) -> ChunkRecord:
    return ChunkRecord(id, file, page, heading, text, normalize(text))


@dataclass(frozen=True)
class Retrieved:
    chunk_id: uuid.UUID
    score: float


Retriever = Callable[[str], list[Retrieved]]


def relevant_chunk_ids(
    evidence: GoldEvidence,
    chunks: Sequence[ChunkRecord],
) -> set[uuid.UUID]:
    """Chunks that hold the evidence quote. An empty set means the evidence is unreachable."""
    needle = normalize(evidence.quote)
    candidates = [
        chunk
        for chunk in chunks
        if chunk.file == evidence.file
        and (evidence.page is None or chunk.page == evidence.page)
    ]
    whole_quote_matches = {
        chunk.id for chunk in candidates if needle in chunk.normalized
    }
    if whole_quote_matches:
        return whole_quote_matches

    # A chunk boundary may cut the quote in two. Accept a chunk that holds at least
    # half of it (and at least MIN_PARTIAL_CHARS) at the start or at the end.
    size = max(MIN_PARTIAL_CHARS, -(-len(needle) // 2))
    if size >= len(needle):
        return set()

    head, tail = needle[:size], needle[-size:]
    return {
        chunk.id
        for chunk in candidates
        if head in chunk.normalized or tail in chunk.normalized
    }


@dataclass
class QuestionResult:
    id: str
    category: str
    question: str
    n_evidence: int
    expected: list[str]
    metrics: dict[str, float]
    first_ranks: list[int | None]
    top: list[dict]


def _expected(question: GoldQuestion) -> list[str]:
    lines = []
    for evidence in question.gold:
        where = (
            f"{evidence.file} page {evidence.page}"
            if evidence.page
            else evidence.file
        )
        lines.append(f"{where}: {evidence.quote[:70]}")
    return lines


def _top_entry(
    retrieved: Retrieved,
    by_id: dict[uuid.UUID, ChunkRecord],
) -> dict:
    chunk = by_id.get(retrieved.chunk_id)
    return {
        "chunk_id": str(retrieved.chunk_id),
        "score": round(retrieved.score, 4),
        "file": chunk.file if chunk else None,
        "page": chunk.page if chunk else None,
        "heading": chunk.heading if chunk else None,
        "preview": (
            chunk.text[:PREVIEW_CHARS].replace("\n", " ")
            if chunk
            else None
        ),
    }


@dataclass
class RetrievalEvaluation:
    results: list[QuestionResult] = field(default_factory=list)
    unreachable: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    top1_by_behavior: dict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )

    @property
    def misses(self) -> list[QuestionResult]:
        """Questions whose evidence is not in the top 3."""
        return [result for result in self.results if result.metrics["hit@3"] == 0.0]

    def summary(self) -> dict:
        def block(rows: list[QuestionResult]) -> dict[str, float]:
            return {
                name: round(
                    statistics.fmean(result.metrics[name] for result in rows),
                    4,
                )
                for name in METRIC_NAMES
            }

        def median(values: list[float]) -> float | None:
            return round(statistics.median(values), 4) if values else None

        by_category: dict[str, list[QuestionResult]] = defaultdict(list)
        for result in self.results:
            by_category[result.category].append(result)

        return {
            "questions_scored": len(self.results),
            "questions_skipped": len(self.skipped),
            "evidences_unreachable": len(self.unreachable),
            "overall": block(self.results) if self.results else {},
            "by_category": {
                category: {"n": len(rows), **block(rows)}
                for category, rows in sorted(by_category.items())
            },
            "top1_score_median": {
                behavior: median(self.top1_by_behavior.get(behavior, []))
                for behavior in BEHAVIORS
            },
        }


def evaluate_retrieval(
    questions: Sequence[GoldQuestion],
    chunks: Sequence[ChunkRecord],
    retriever: Retriever,
) -> RetrievalEvaluation:
    by_id = {chunk.id: chunk for chunk in chunks}
    evaluation = RetrievalEvaluation()

    for question in questions:
        if question.expected_behavior != "answer":
            # Not scored here, but the top similarity score tells us where an
            # "I don't know" threshold could sit.
            retrieved = retriever(question.question)[:DEPTH]
            if retrieved:
                evaluation.top1_by_behavior[question.expected_behavior].append(
                    retrieved[0].score
                )
            continue

        evidence_sets: list[set[uuid.UUID]] = []
        for gold_evidence in question.gold:
            ids = relevant_chunk_ids(gold_evidence, chunks)
            if ids:
                evidence_sets.append(ids)
            else:
                evaluation.unreachable.append(
                    {
                        "question": question.id,
                        "file": gold_evidence.file,
                        "page": gold_evidence.page,
                        "quote": gold_evidence.quote,
                    }
                )

        if not evidence_sets:
            evaluation.skipped.append(question.id)
            continue

        retrieved = retriever(question.question)[:DEPTH]
        ranking = [item.chunk_id for item in retrieved]

        scores = {
            f"hit@{k}": metrics.hit_at_k(ranking, evidence_sets, k)
            for k in HIT_KS
        }
        scores["precision@5"] = metrics.precision_at_k(
            ranking, evidence_sets, 5
        )
        scores["precision@10"] = metrics.precision_at_k(
            ranking, evidence_sets, 10
        )
        scores["recall@5"] = metrics.recall_at_k(ranking, evidence_sets, 5)
        scores["recall@10"] = metrics.recall_at_k(ranking, evidence_sets, 10)
        scores["mrr@10"] = metrics.reciprocal_rank(
            ranking, evidence_sets, DEPTH
        )
        scores["ndcg@10"] = metrics.ndcg_at_k(
            ranking, evidence_sets, DEPTH
        )

        evaluation.results.append(
            QuestionResult(
                id=question.id,
                category=question.category,
                question=question.question,
                n_evidence=len(evidence_sets),
                expected=_expected(question),
                metrics=scores,
                first_ranks=metrics.first_ranks(
                    ranking, evidence_sets, DEPTH
                ),
                top=[
                    _top_entry(item, by_id)
                    for item in retrieved[:TOP_SHOWN]
                ],
            )
        )

        if retrieved:
            evaluation.top1_by_behavior["answer"].append(retrieved[0].score)

    return evaluation
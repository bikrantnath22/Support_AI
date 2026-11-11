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

DEPTH = 10  # every retriever is asked for (at least) this many results; only the first 10 count
HIT_KS = (1, 3, 5, 10)
METRIC_NAMES = [f"hit@{k}" for k in HIT_KS] + ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
MIN_PARTIAL_CHARS = 20
PREVIEW_CHARS = 90
TOP_SHOWN = 5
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
    id: uuid.UUID, file: str, page: int | None, heading: str | None, text: str
) -> ChunkRecord:
    return ChunkRecord(id, file, page, heading, text, normalize(text))


@dataclass(frozen=True)
class Retrieved:
    chunk_id: uuid.UUID
    score: float


Retriever = Callable[[str], list[Retrieved]]


def relevant_chunk_ids(evidence: GoldEvidence, chunks: Sequence[ChunkRecord]) -> set[uuid.UUID]:
    """Chunks that hold the evidence quote. An empty set means the evidence is unreachable."""
    needle = normalize(evidence.quote)
    candidates = [
        c
        for c in chunks
        if c.file == evidence.file and (evidence.page is None or c.page == evidence.page)
    ]
    whole = {c.id for c in candidates if needle in c.normalized}
    if whole:
        return whole

    # A chunk boundary may cut the quote in two. Accept a chunk that holds at least half of it
    # (and at least MIN_PARTIAL_CHARS) at the start or at the end.
    size = max(MIN_PARTIAL_CHARS, -(-len(needle) // 2))
    if size >= len(needle):
        return set()
    head, tail = needle[:size], needle[-size:]
    return {c.id for c in candidates if head in c.normalized or tail in c.normalized}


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
    for g in question.gold:
        where = f"{g.file} page {g.page}" if g.page else g.file
        lines.append(f"{where}: {g.quote[:70]}")
    return lines


def _top_entry(r: Retrieved, by_id: dict[uuid.UUID, ChunkRecord]) -> dict:
    c = by_id.get(r.chunk_id)
    return {
        "chunk_id": str(r.chunk_id),
        "score": round(r.score, 4),
        "file": c.file if c else None,
        "page": c.page if c else None,
        "heading": c.heading if c else None,
        "preview": c.text[:PREVIEW_CHARS].replace("\n", " ") if c else None,
    }


@dataclass
class RetrievalEvaluation:
    results: list[QuestionResult] = field(default_factory=list)
    unreachable: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    top1_by_behavior: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    @property
    def misses(self) -> list[QuestionResult]:
        """Questions whose evidence is not in the top 3."""
        return [r for r in self.results if r.metrics["hit@3"] == 0.0]

    def summary(self) -> dict:
        def block(rows: list[QuestionResult]) -> dict[str, float]:
            return {
                name: round(statistics.fmean(r.metrics[name] for r in rows), 4)
                for name in METRIC_NAMES
            }

        def median(values: list[float]) -> float | None:
            return round(statistics.median(values), 4) if values else None

        by_category: dict[str, list[QuestionResult]] = defaultdict(list)
        for r in self.results:
            by_category[r.category].append(r)

        return {
            "questions_scored": len(self.results),
            "questions_skipped": len(self.skipped),
            "evidences_unreachable": len(self.unreachable),
            "overall": block(self.results) if self.results else {},
            "by_category": {
                cat: {"n": len(rows), **block(rows)} for cat, rows in sorted(by_category.items())
            },
            "top1_score_median": {
                b: median(self.top1_by_behavior.get(b, [])) for b in BEHAVIORS
            },
        }


def evaluate_retrieval(
    questions: Sequence[GoldQuestion], chunks: Sequence[ChunkRecord], retriever: Retriever
) -> RetrievalEvaluation:
    by_id = {c.id: c for c in chunks}
    evaluation = RetrievalEvaluation()

    for q in questions:
        if q.expected_behavior != "answer":
            # Not scored here, but the top similarity score tells us where an
            # "I don't know" threshold could sit.
            retrieved = retriever(q.question)[:DEPTH]
            if retrieved:
                evaluation.top1_by_behavior[q.expected_behavior].append(retrieved[0].score)
            continue

        evidence_sets: list[set[uuid.UUID]] = []
        for g in q.gold:
            ids = relevant_chunk_ids(g, chunks)
            if ids:
                evidence_sets.append(ids)
            else:
                evaluation.unreachable.append(
                    {"question": q.id, "file": g.file, "page": g.page, "quote": g.quote}
                )
        if not evidence_sets:
            evaluation.skipped.append(q.id)
            continue

        retrieved = retriever(q.question)[:DEPTH]
        ranking = [r.chunk_id for r in retrieved]
        scores = {f"hit@{k}": metrics.hit_at_k(ranking, evidence_sets, k) for k in HIT_KS}
        scores["recall@5"] = metrics.recall_at_k(ranking, evidence_sets, 5)
        scores["recall@10"] = metrics.recall_at_k(ranking, evidence_sets, 10)
        scores["mrr@10"] = metrics.reciprocal_rank(ranking, evidence_sets, DEPTH)
        scores["ndcg@10"] = metrics.ndcg_at_k(ranking, evidence_sets, DEPTH)

        evaluation.results.append(
            QuestionResult(
                id=q.id,
                category=q.category,
                question=q.question,
                n_evidence=len(evidence_sets),
                expected=_expected(q),
                metrics=scores,
                first_ranks=metrics.first_ranks(ranking, evidence_sets, DEPTH),
                top=[_top_entry(r, by_id) for r in retrieved[:TOP_SHOWN]],
            )
        )
        if retrieved:
            evaluation.top1_by_behavior["answer"].append(retrieved[0].score)

    return evaluation
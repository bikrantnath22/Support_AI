"""Retrieval metrics. Pure functions: no database, no model.

A ranking is a list of chunk ids, best first. An evidence set is the set of chunk ids that
contain one required piece of evidence; a question that needs two quotes has two sets.
An evidence is covered at the first rank whose chunk belongs to its set.
"""

import math
import uuid
from collections import defaultdict
from collections.abc import Sequence

EvidenceSets = Sequence[set[uuid.UUID]]


def _check(evidence_sets: EvidenceSets) -> None:
    if not evidence_sets or any(not evidence for evidence in evidence_sets):
        raise ValueError(
            "a question needs at least one evidence, and no evidence set may be empty"
        )


def first_ranks(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> list[int | None]:
    """1-based rank where each evidence is first covered within the top k, or None."""
    top = list(ranking[:k])
    return [
        next(
            (
                rank
                for rank, chunk_id in enumerate(top, start=1)
                if chunk_id in evidence
            ),
            None,
        )
        for evidence in evidence_sets
    ]


def precision_at_k(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> float:
    """Fraction of the top k chunks that contain at least one gold evidence."""
    _check(evidence_sets)
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant_chunks = set().union(*evidence_sets)
    relevant_count = sum(
        chunk_id in relevant_chunks for chunk_id in ranking[:k]
    )
    return relevant_count / k


def hit_at_k(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> float:
    _check(evidence_sets)
    return (
        1.0
        if any(rank is not None for rank in first_ranks(ranking, evidence_sets, k))
        else 0.0
    )


def recall_at_k(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> float:
    _check(evidence_sets)
    ranks = first_ranks(ranking, evidence_sets, k)
    return sum(rank is not None for rank in ranks) / len(ranks)


def reciprocal_rank(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> float:
    _check(evidence_sets)
    found = [
        rank
        for rank in first_ranks(ranking, evidence_sets, k)
        if rank is not None
    ]
    return 1.0 / min(found) if found else 0.0


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def ndcg_at_k(
    ranking: Sequence[uuid.UUID],
    evidence_sets: EvidenceSets,
    k: int,
) -> float:
    """Evidence-level nDCG.

    A chunk earns credit only for evidence not covered above it. The ideal order
    puts the chunk covering the most still-uncovered evidence first, so a single
    chunk that holds two required quotes can score a perfect 1.0.
    """
    _check(evidence_sets)

    covered: set[int] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranking[:k], start=1):
        newly_covered = {
            index
            for index, evidence in enumerate(evidence_sets)
            if index not in covered and chunk_id in evidence
        }
        covered |= newly_covered
        dcg += len(newly_covered) * _discount(rank)

    covers: dict[uuid.UUID, set[int]] = defaultdict(set)
    for index, evidence in enumerate(evidence_sets):
        for chunk_id in evidence:
            covers[chunk_id].add(index)

    remaining = set(range(len(evidence_sets)))
    ideal = 0.0
    for rank in range(1, k + 1):
        if not remaining:
            break
        gain = max(
            covers.values(),
            key=lambda covered_evidence: len(covered_evidence & remaining),
        ) & remaining
        if not gain:
            break
        ideal += len(gain) * _discount(rank)
        remaining -= gain

    return min(1.0, dcg / ideal)
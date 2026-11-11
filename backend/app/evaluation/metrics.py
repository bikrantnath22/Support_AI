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
    if not evidence_sets or any(not s for s in evidence_sets):
        raise ValueError("a question needs at least one evidence, and no evidence set may be empty")


def first_ranks(
    ranking: Sequence[uuid.UUID], evidence_sets: EvidenceSets, k: int
) -> list[int | None]:
    """1-based rank where each evidence is first covered within the top k, or None."""
    top = list(ranking[:k])
    return [
        next((i for i, chunk_id in enumerate(top, start=1) if chunk_id in evidence), None)
        for evidence in evidence_sets
    ]


def hit_at_k(ranking: Sequence[uuid.UUID], evidence_sets: EvidenceSets, k: int) -> float:
    _check(evidence_sets)
    return 1.0 if any(r is not None for r in first_ranks(ranking, evidence_sets, k)) else 0.0


def recall_at_k(ranking: Sequence[uuid.UUID], evidence_sets: EvidenceSets, k: int) -> float:
    _check(evidence_sets)
    ranks = first_ranks(ranking, evidence_sets, k)
    return sum(r is not None for r in ranks) / len(ranks)


def reciprocal_rank(ranking: Sequence[uuid.UUID], evidence_sets: EvidenceSets, k: int) -> float:
    _check(evidence_sets)
    found = [r for r in first_ranks(ranking, evidence_sets, k) if r is not None]
    return 1.0 / min(found) if found else 0.0


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def ndcg_at_k(ranking: Sequence[uuid.UUID], evidence_sets: EvidenceSets, k: int) -> float:
    """Evidence-level nDCG. A chunk earns credit only for evidences nothing above it covered.

    The ideal order puts the chunk covering the most still-uncovered evidences first, so a
    single chunk that holds two required quotes can score a perfect 1.0.
    """
    _check(evidence_sets)

    covered: set[int] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranking[:k], start=1):
        newly = {j for j, ev in enumerate(evidence_sets) if j not in covered and chunk_id in ev}
        covered |= newly
        dcg += len(newly) * _discount(rank)

    covers: dict[uuid.UUID, set[int]] = defaultdict(set)
    for j, evidence in enumerate(evidence_sets):
        for chunk_id in evidence:
            covers[chunk_id].add(j)
    remaining = set(range(len(evidence_sets)))
    ideal = 0.0
    for rank in range(1, k + 1):
        if not remaining:
            break
        gain = max(covers.values(), key=lambda s: len(s & remaining)) & remaining
        if not gain:
            break
        ideal += len(gain) * _discount(rank)
        remaining -= gain
    return min(1.0, dcg / ideal)
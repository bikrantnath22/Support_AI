"""Rank fusion helpers for retrieval evaluation."""

from collections.abc import Sequence

from app.evaluation.retrieval_eval import DEPTH, Retrieved, Retriever


def reciprocal_rank_fusion(
    retrievers: Sequence[Retriever],
    *,
    limit: int = DEPTH,
    rank_constant: int = 60,
) -> Retriever:
    """Combine retriever rankings using reciprocal rank fusion."""
    if not retrievers:
        raise ValueError("At least one retriever is required.")
    if limit < 1:
        raise ValueError("limit must be at least 1.")
    if rank_constant < 1:
        raise ValueError("rank_constant must be at least 1.")

    def retrieve(question: str) -> list[Retrieved]:
        fused_scores: dict[object, float] = {}

        for retriever in retrievers:
            seen_in_this_ranking = set()

            for rank, result in enumerate(retriever(question), start=1):
                if result.chunk_id in seen_in_this_ranking:
                    continue

                seen_in_this_ranking.add(result.chunk_id)
                fused_scores[result.chunk_id] = (
                    fused_scores.get(result.chunk_id, 0.0)
                    + 1.0 / (rank_constant + rank)
                )

        ordered = sorted(
            fused_scores.items(),
            key=lambda item: (-item[1], str(item[0])),
        )[:limit]

        return [
            Retrieved(chunk_id=chunk_id, score=score)
            for chunk_id, score in ordered
        ]

    return retrieve
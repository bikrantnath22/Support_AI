import uuid

import pytest

from app.evaluation.hybrid_retrieval import reciprocal_rank_fusion
from app.evaluation.retrieval_eval import Retrieved


def test_rrf_combines_rankings_and_ignores_input_score_scales():
    chunk_a = uuid.uuid4()
    chunk_b = uuid.uuid4()
    chunk_c = uuid.uuid4()

    first = lambda _question: [
        Retrieved(chunk_id=chunk_a, score=0.01),
        Retrieved(chunk_id=chunk_b, score=999.0),
    ]
    second = lambda _question: [
        Retrieved(chunk_id=chunk_b, score=0.0),
        Retrieved(chunk_id=chunk_c, score=1000.0),
    ]

    fused = reciprocal_rank_fusion(
        (first, second),
        limit=3,
        rank_constant=1,
    )
    results = fused("question")

    assert [result.chunk_id for result in results] == [
        chunk_b,
        chunk_a,
        chunk_c,
    ]
    assert results[0].score == pytest.approx(1 / 3 + 1 / 2)
    assert results[1].score == pytest.approx(1 / 2)
    assert results[2].score == pytest.approx(1 / 3)


def test_rrf_counts_a_duplicate_chunk_once_per_retriever():
    chunk_a = uuid.uuid4()
    chunk_b = uuid.uuid4()

    def retriever(_question):
        return [
            Retrieved(chunk_id=chunk_a, score=0.1),
            Retrieved(chunk_id=chunk_a, score=9.0),
            Retrieved(chunk_id=chunk_b, score=1.0),
        ]

    fused = reciprocal_rank_fusion(
        (retriever,),
        limit=3,
        rank_constant=1,
    )
    results = fused("question")

    assert [result.chunk_id for result in results] == [chunk_a, chunk_b]
    assert results[0].score == pytest.approx(1 / 2)
    assert results[1].score == pytest.approx(1 / 4)


def test_rrf_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="At least one retriever"):
        reciprocal_rank_fusion(())

    with pytest.raises(ValueError, match="limit"):
        reciprocal_rank_fusion((lambda _question: [],), limit=0)

    with pytest.raises(ValueError, match="rank_constant"):
        reciprocal_rank_fusion((lambda _question: [],), rank_constant=0)
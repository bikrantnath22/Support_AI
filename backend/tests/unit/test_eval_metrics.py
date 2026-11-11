import math
import uuid

import pytest

from app.evaluation import metrics

A, B, C, D, E = (uuid.uuid4() for _ in range(5))
RANKING = [A, B, C, D, E]


def test_first_ranks_respects_k():
    sets = [{C}, {E}]
    assert metrics.first_ranks(RANKING, sets, 5) == [3, 5]
    assert metrics.first_ranks(RANKING, sets, 3) == [3, None]
    assert metrics.first_ranks(RANKING, sets, 2) == [None, None]


def test_single_evidence_at_rank_three():
    sets = [{C}]
    assert metrics.hit_at_k(RANKING, sets, 1) == 0.0
    assert metrics.hit_at_k(RANKING, sets, 3) == 1.0
    assert metrics.recall_at_k(RANKING, sets, 5) == 1.0
    assert metrics.reciprocal_rank(RANKING, sets, 10) == pytest.approx(1 / 3)
    assert metrics.ndcg_at_k(RANKING, sets, 10) == pytest.approx(1 / math.log2(4))


def test_missing_evidence_scores_zero():
    sets = [{uuid.uuid4()}]
    assert metrics.hit_at_k(RANKING, sets, 10) == 0.0
    assert metrics.recall_at_k(RANKING, sets, 10) == 0.0
    assert metrics.reciprocal_rank(RANKING, sets, 10) == 0.0
    assert metrics.ndcg_at_k(RANKING, sets, 10) == 0.0


def test_evidence_below_the_cut_off_does_not_count():
    ranking = [uuid.uuid4() for _ in range(10)] + [C]  # C is at rank 11
    sets = [{C}]
    assert metrics.hit_at_k(ranking, sets, 10) == 0.0
    assert metrics.reciprocal_rank(ranking, sets, 10) == 0.0
    assert metrics.ndcg_at_k(ranking, sets, 10) == 0.0
    assert metrics.hit_at_k(ranking, sets, 11) == 1.0


def test_partial_coverage_of_a_multi_evidence_question():
    sets = [{A}, {E}]
    assert metrics.hit_at_k(RANKING, sets, 1) == 1.0
    assert metrics.recall_at_k(RANKING, sets, 3) == 0.5
    assert metrics.recall_at_k(RANKING, sets, 5) == 1.0
    assert metrics.reciprocal_rank(RANKING, sets, 10) == 1.0


def test_ndcg_with_two_evidences_in_separate_chunks():
    sets = [{A}, {C}]
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert metrics.ndcg_at_k(RANKING, sets, 10) == pytest.approx(expected)


def test_one_chunk_holding_two_evidences_can_score_perfectly():
    sets = [{A}, {A, B}]
    assert metrics.ndcg_at_k([A, B, C], sets, 10) == pytest.approx(1.0)
    assert metrics.recall_at_k([A], sets, 1) == 1.0


def test_perfect_ranking_scores_one():
    sets = [{A}, {B}, {C}]
    assert metrics.ndcg_at_k([A, B, C, D], sets, 10) == pytest.approx(1.0)


def test_extra_relevant_chunks_do_not_change_the_score():
    sets = [{A, B}]  # two overlapping chunks hold the same evidence
    assert metrics.reciprocal_rank([A, B, C], sets, 10) == 1.0
    assert metrics.ndcg_at_k([A, B, C], sets, 10) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([C, A, B], sets, 10) == pytest.approx(1 / math.log2(3))


@pytest.mark.parametrize("bad", [[], [set()], [{A}, set()]])
def test_empty_evidence_is_rejected(bad):
    for function in (metrics.hit_at_k, metrics.recall_at_k, metrics.reciprocal_rank, metrics.ndcg_at_k):
        with pytest.raises(ValueError):
            function(RANKING, bad, 10)
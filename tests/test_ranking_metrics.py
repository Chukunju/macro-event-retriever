import math

from eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_precision_counts_only_fully_relevant_results():
    assert precision_at_k([2, 0, 2, 1, 0], 5) == 0.4
    assert precision_at_k([2, 0, 2, 1, 0], 3) == 2 / 3


def test_recall_is_share_of_all_relevant_events_found():
    assert recall_at_k([2, 0, 2, 1, 2], total_relevant=4, k=3) == 0.5


def test_reciprocal_rank_uses_the_first_relevant_position():
    assert reciprocal_rank([0, 1, 2]) == 1 / 3
    assert reciprocal_rank([0, 1, 1]) == 0.0
    assert reciprocal_rank([2]) == 1.0


def test_ndcg_matches_a_hand_calculation():
    ranked, everything = [2, 0, 1], [2, 1, 0, 0, 2]
    dcg = 3 / math.log2(2) + 0 + 1 / math.log2(4)
    ideal = 3 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    assert abs(ndcg_at_k(ranked, everything, 3) - dcg / ideal) < 1e-12


def test_ndcg_is_one_for_a_perfect_ranking_and_zero_without_relevant_events():
    assert ndcg_at_k([2, 2, 1, 0], [0, 1, 2, 2], 4) == 1.0
    assert ndcg_at_k([0, 0], [0, 0], 2) == 0.0

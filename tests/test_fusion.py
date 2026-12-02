from src.retrieval.hybrid import rrf


def test_item_in_both_lists_wins():
    fused = rrf([[1, 2, 3], [3, 4, 5]])
    assert fused[0][0] == 3          # rank 3 + rank 1 beats rank 1 only


def test_scores_use_ranks_only():
    fused = dict(rrf([[10, 20]], k=60))
    assert abs(fused[10] - 1 / 61) < 1e-9
    assert abs(fused[20] - 1 / 62) < 1e-9
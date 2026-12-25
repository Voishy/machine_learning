import pytest

from voishy_scoring.metrics import bootstrap_diff_ci, pearson, rate


def test_pearson_perfect():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_pearson_hand_worked():
    assert pearson([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_pearson_constant_is_none():
    assert pearson([5, 5, 5], [1, 2, 3]) is None


def test_pearson_too_short_is_none():
    assert pearson([1], [1]) is None


def test_bootstrap_clear_winner():
    expert = [float(i % 11) for i in range(30)]
    speakers = [f"s{i // 5}" for i in range(30)]
    low, high = bootstrap_diff_ci(expert, [10 - e for e in expert], expert, speakers)
    assert 0 < low <= high


def test_bootstrap_resamples_speakers():
    with pytest.raises(ValueError, match="need at least 2 speakers"):
        bootstrap_diff_ci([1, 2], [2, 1], [1, 2], ["a", "a"])


def test_rate():
    assert rate(9, 10) == 0.9
    assert rate(0, 0) is None

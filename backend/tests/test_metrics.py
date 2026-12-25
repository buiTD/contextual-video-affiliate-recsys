"""Boundary tests for ranking metrics (plan v1), written red-first."""

import math

import numpy as np
import pytest
from evaluation.metrics import coverage, global_idcg, hit_rate, ild, mrr, ndcg


def test_hit_rate_topk_hit() -> None:
    assert hit_rate(["a", "b", "c"], {"c"}, 3) == 1.0


def test_hit_rate_beyond_k_zero() -> None:
    assert hit_rate(["a", "b", "c"], {"c"}, 2) == 0.0


def test_hit_rate_empty_zero() -> None:
    assert hit_rate([], {"a"}, 5) == 0.0
    assert hit_rate(["a"], set(), 5) == 0.0


def test_mrr_first_one() -> None:
    assert mrr(["a", "b"], {"a"}, 5) == 1.0


def test_mrr_third_one_third() -> None:
    assert mrr(["a", "b", "c"], {"c"}, 5) == pytest.approx(1 / 3)


def test_mrr_beyond_k_zero() -> None:
    assert mrr(["a", "b", "c"], {"c"}, 2) == 0.0


def test_mrr_no_relevant_zero() -> None:
    assert mrr(["a", "b"], set(), 5) == 0.0


def test_ndcg_perfect_one() -> None:
    gains = {"a": 2.0, "b": 1.0}
    idcg = global_idcg(gains.values(), 2)
    assert ndcg(["a", "b"], gains, 2, idcg) == pytest.approx(1.0)


def test_ndcg_worst_order_value() -> None:
    gains = {"a": 2.0, "b": 1.0}
    idcg = 2.0 + 1.0 / math.log2(3)
    got = ndcg(["b", "a"], gains, 2, idcg)
    assert got == pytest.approx((1.0 + 2.0 / math.log2(3)) / idcg)


def test_ndcg_zero_idcg_zero() -> None:
    assert ndcg(["a"], {"a": 1.0}, 1, 0.0) == 0.0


def test_ndcg_missing_gain_zero() -> None:
    assert ndcg(["x"], {"a": 1.0}, 1, 1.0) == 0.0


def test_global_idcg_sorts_and_truncates() -> None:
    assert global_idcg([1.0, 3.0, 2.0], 2) == pytest.approx(3.0 + 2.0 / math.log2(3))


def test_ild_identical_or_single_zero() -> None:
    v = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert ild(v) == pytest.approx(0.0, abs=1e-9)
    assert ild(v[:1]) == 0.0


def test_ild_orthogonal_one() -> None:
    v = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ild(v) == pytest.approx(1.0)
    assert ild(np.array([[2.0, 0.0], [0.0, 3.0]])) == pytest.approx(1.0)


def test_ndcg_truncates_at_k() -> None:
    gains = {"a": 3.0, "b": 2.0, "c": 1.0}
    idcg = global_idcg(gains.values(), 2)
    got = ndcg(["c", "a", "b"], gains, 2, idcg)
    assert got == pytest.approx((1.0 + 3.0 / math.log2(3)) / idcg)


def test_coverage_union_counts_once() -> None:
    assert coverage([["a", "b"], ["b", "c"]], 4) == pytest.approx(0.75)


def test_coverage_empty_zero() -> None:
    assert coverage([], 4) == 0.0
    assert coverage([["a"]], 0) == 0.0

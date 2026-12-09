"""Unit tests for the calibrated hybrid scorer (plan 4.3), written red-first."""

import numpy as np
import pytest

from app.services.reranker import (
    W_CAT,
    W_CTX,
    W_PEN,
    W_PERS,
    alpha,
    beta_smooth,
    compute_hybrid_scores,
    min_max_local,
)


def test_min_max_maps_bounds_and_midpoint() -> None:
    z = np.array([2.0, 4.0, 6.0])
    got = min_max_local(z)
    assert got[0] == 0.0
    assert got[-1] == pytest.approx(1.0)
    assert got[1] == pytest.approx(0.5)


def test_min_max_single_element_is_zero() -> None:
    assert min_max_local(np.array([3.0]))[0] == 0.0


def test_min_max_empty_stays_empty() -> None:
    assert min_max_local(np.empty(0)).shape == (0,)


def test_beta_smooth_dislike_prior() -> None:
    d = np.array([0, 1, 5])
    n = np.array([0, 10, 10])
    got = beta_smooth(d, n, 10, 0.10)
    assert got[0] == pytest.approx(0.10)
    assert got[1] == pytest.approx(0.10)
    assert got[2] == pytest.approx(0.30)


def test_beta_smooth_ctr_prior() -> None:
    got = beta_smooth(np.array([0]), np.array([0]), 20, 0.05)
    assert got[0] == pytest.approx(0.05)


def test_alpha_gate() -> None:
    assert alpha(0) == 0.0
    assert alpha(3) == pytest.approx(0.5)
    assert alpha(300) == pytest.approx(300 / 303)


def _inputs(k: int = 2) -> dict:
    return {
        "ctx_cos": np.array([0.8, 0.8]),
        "pers": None,
        "n_u": 0,
        "cat_affinity": np.array([1.0, 1.0]),
        "n_dislike": np.array([0, 0]),
        "n_impr": np.array([0, 0]),
    }


def test_dislike_penalty_lowers_score() -> None:
    args = _inputs()
    clean = compute_hybrid_scores(**args)
    args["n_dislike"] = np.array([10, 0])
    args["n_impr"] = np.array([10, 0])
    penalized = compute_hybrid_scores(**args)
    assert penalized[0] < clean[0]
    assert penalized[1] == pytest.approx(clean[1])
    assert penalized[0] == pytest.approx(clean[0] - W_PEN * (11 / 20 - 0.10))


def test_no_profile_ignores_pers() -> None:
    args = _inputs()
    base = compute_hybrid_scores(**args)
    args["pers"] = np.array([1.0, 0.0])
    assert compute_hybrid_scores(**args) == pytest.approx(base)


def test_profile_weight_grows_with_alpha() -> None:
    args = _inputs()
    args["pers"] = np.array([1.0, 0.0])
    args["n_u"] = 3
    got = compute_hybrid_scores(**args)
    assert got[0] - got[1] == pytest.approx(alpha(3) * W_PERS * 1.0)


def test_category_affinity_adds_weighted_term() -> None:
    args = _inputs()
    args["cat_affinity"] = np.array([1.0, 0.0])
    got = compute_hybrid_scores(**args)
    assert got[0] - got[1] == pytest.approx(W_CAT)


def test_ctx_term_uses_local_min_max() -> None:
    args = _inputs()
    args["ctx_cos"] = np.array([0.9, 0.5])
    got = compute_hybrid_scores(**args)
    assert got[0] - got[1] == pytest.approx(W_CTX)


def test_empty_candidates_return_empty() -> None:
    got = compute_hybrid_scores(
        ctx_cos=np.empty(0),
        pers=None,
        n_u=0,
        cat_affinity=np.empty(0),
        n_dislike=np.empty(0),
        n_impr=np.empty(0),
    )
    assert got.shape == (0,)

"""Calibrated hybrid scorer v1: local min-max, tier-1 EB dislike, alpha gate (plan 4.3)."""

from __future__ import annotations

import numpy as np

# Untuned v1 defaults; calibrate from beta logs at N28, not before.
W_CTX = 1.0
W_PERS = 0.6
W_CAT = 0.2
W_PEN = 1.0
P0_DIS = 0.10
_DISLIKE_PRIOR_N = 10
_ALPHA_PRIOR = 3


def min_max_local(z: np.ndarray) -> np.ndarray:
    """Min-max over the candidate set R; a single value degenerates to 0."""
    if z.size == 0:
        return z
    lo = z.min()
    return (z - lo) / (z.max() - lo + 1e-9)


def beta_smooth(
    successes: np.ndarray, trials: np.ndarray, prior_n: float, prior_mean: float
) -> np.ndarray:
    """Beta-binomial posterior mean: (successes + prior_n*prior_mean)/(trials + prior_n)."""
    return (successes + prior_n * prior_mean) / (trials + prior_n)


def alpha(n_u: int) -> float:
    """Personalization gate n_u/(n_u+3): cold users get no profile influence."""
    return n_u / (n_u + _ALPHA_PRIOR)


def compute_hybrid_scores(
    ctx_cos: np.ndarray,
    pers: np.ndarray | None,
    n_u: int,
    cat_affinity: np.ndarray,
    n_dislike: np.ndarray,
    n_impr: np.ndarray,
) -> np.ndarray:
    """Hybrid score over candidate set R; mm_R is local to R, not global."""
    if ctx_cos.size == 0:
        return ctx_cos
    p_dis = beta_smooth(n_dislike, n_impr, _DISLIKE_PRIOR_N, P0_DIS)
    score = W_CTX * min_max_local(ctx_cos) + W_CAT * cat_affinity
    score = score - W_PEN * np.maximum(0.0, p_dis - P0_DIS)
    if pers is not None and n_u > 0:
        score = score + alpha(n_u) * W_PERS * min_max_local(pers)
    return score

"""Ranking metrics from scratch (plan v1): HitRate, MRR, NDCG with global IDCG, ILD, Coverage."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np


def hit_rate(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(item in relevant for item in ranked[:k]))


def mrr(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    for pos, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1.0 / pos
    return 0.0


def global_idcg(gains: Iterable[float], k: int) -> float:
    """Ideal DCG over the whole relevance pool, not over the returned list."""
    top = sorted(gains, reverse=True)[:k]
    return sum(g / math.log2(pos + 1) for pos, g in enumerate(top, start=1))


def ndcg(ranked: Sequence[str], gains: Mapping[str, float], k: int, idcg: float) -> float:
    if idcg <= 0:
        return 0.0
    dcg = sum(
        gains.get(item, 0.0) / math.log2(pos + 1) for pos, item in enumerate(ranked[:k], start=1)
    )
    return dcg / idcg


def ild(vectors: np.ndarray) -> float:
    """Intra-list diversity: mean pairwise cosine distance; rows normalized here."""
    if vectors.shape[0] < 2:
        return 0.0
    v = vectors / (np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-10)
    sims = v @ v.T
    iu = np.triu_indices(v.shape[0], k=1)
    return float(1.0 - sims[iu].mean())


def coverage(recommended: Iterable[Iterable[str]], catalog_size: int) -> float:
    if catalog_size <= 0:
        return 0.0
    seen = {item for rec in recommended for item in rec}
    return len(seen) / catalog_size

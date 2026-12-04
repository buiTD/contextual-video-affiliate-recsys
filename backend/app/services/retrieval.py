"""In-RAM soft candidate generation: top-20 in-category + top-10 global (plan 4.2)."""

from __future__ import annotations

import numpy as np

from app.services.catalog_index import CatalogIndex

IN_CATEGORY = 20
GLOBAL = 10


def _top(sims: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    return idx[np.argsort(-sims[idx], kind="stable")[:k]].tolist()


def soft_candidates(index: CatalogIndex, query_emb: np.ndarray, category: str) -> list[int]:
    """Row indices: top-20 within category then top-10 outside; stable tie-break."""
    if len(index) == 0:
        return []
    sims = index.emb_ctx @ query_emb
    in_mask = np.asarray(index.categories) == category
    return _top(sims, in_mask, IN_CATEGORY) + _top(sims, ~in_mask, GLOBAL)

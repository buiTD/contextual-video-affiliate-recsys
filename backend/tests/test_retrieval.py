"""Unit tests for in-RAM soft candidate generation (no network)."""

import numpy as np

from app.services.catalog_index import CatalogIndex
from app.services.retrieval import GLOBAL, IN_CATEGORY, soft_candidates


def _index() -> CatalogIndex:
    return CatalogIndex(
        ids=["a", "b", "c", "d"],
        names=["a", "b", "c", "d"],
        categories=["book", "book", "tech", "tech"],
        prices=[1.0] * 4,
        emb_ctx=np.eye(4, dtype=np.float32),
    )


def test_in_category_first_then_global() -> None:
    q = np.array([1, 0, 0, 0], dtype=np.float32)
    assert soft_candidates(_index(), q, "book") == [0, 1, 2, 3]


def test_empty_index_returns_empty() -> None:
    q = np.zeros(4, dtype=np.float32)
    assert soft_candidates(CatalogIndex(), q, "book") == []


def test_unknown_category_falls_back_to_global() -> None:
    q = np.array([1, 0, 0, 0], dtype=np.float32)
    assert soft_candidates(_index(), q, "perfume") == [0, 1, 2, 3]


def test_ties_keep_catalog_order() -> None:
    q = np.ones(4, dtype=np.float32)
    assert soft_candidates(_index(), q, "book") == [0, 1, 2, 3]


def test_caps_and_disjoint_union() -> None:
    n_book, n_tech = 25, 15
    emb = np.zeros((n_book + n_tech, 2), dtype=np.float32)
    emb[:n_book, 0] = np.arange(n_book, 0, -1)
    emb[n_book:, 0] = np.arange(n_tech, 0, -1) * 0.5
    idx = CatalogIndex(
        ids=[f"b{i}" for i in range(n_book)] + [f"t{i}" for i in range(n_tech)],
        categories=["book"] * n_book + ["tech"] * n_tech,
        emb_ctx=emb,
    )
    got = soft_candidates(idx, np.array([1, 0], dtype=np.float32), "book")
    assert len(got) == IN_CATEGORY + GLOBAL
    assert len(set(got)) == len(got)
    assert got[:IN_CATEGORY] == list(range(IN_CATEGORY))
    assert got[IN_CATEGORY:] == list(range(n_book, n_book + GLOBAL))

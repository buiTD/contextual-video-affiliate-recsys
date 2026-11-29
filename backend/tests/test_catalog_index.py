"""Unit tests for the in-RAM catalog index (parsing, loading)."""

import json

import numpy as np
from pipelines.embedder import DIM

from app.services.catalog_index import CatalogIndex


def _row(pid: str) -> dict:
    vec = json.dumps([1.0] + [0.0] * (DIM - 1))
    return {
        "id": pid,
        "name": f"Product {pid}",
        "category": "book",
        "price": 10.0,
        "emb_raw": vec,
        "emb_ctx": vec,
        "emb_centered": vec,
    }


def test_from_rows_parses_vectors_and_fields() -> None:
    idx = CatalogIndex.from_rows([_row("a"), _row("b")])
    assert len(idx) == 2
    assert idx.ids == ["a", "b"]
    assert idx.prices == [10.0, 10.0]
    assert idx.emb_ctx.shape == (2, DIM)
    assert np.allclose(idx.emb_ctx[0], [1.0] + [0.0] * (DIM - 1))


def test_load_uses_client_select() -> None:
    class Result:
        data = [_row("a")]

    class Table:
        def select(self, *cols: str) -> "Table":
            return self

        def execute(self) -> Result:
            return Result()

    class Client:
        def table(self, name: str) -> Table:
            assert name == "products"
            return Table()

    idx = CatalogIndex.load(Client())
    assert len(idx) == 1
    assert idx.ids == ["a"]


def test_empty_index() -> None:
    idx = CatalogIndex()
    assert len(idx) == 0
    assert idx.emb_ctx.shape == (0, DIM)


def test_dim_matches_embedder() -> None:
    from pipelines.embedder import DIM as EMBED_DIM

    assert DIM == EMBED_DIM

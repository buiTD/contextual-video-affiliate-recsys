"""Unit tests for the in-RAM catalog index (parsing, loading, pagination)."""

import json

import numpy as np

from app.services.catalog_index import DIM, CatalogIndex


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
    assert idx.emb_ctx.dtype == np.float32
    assert np.allclose(idx.emb_ctx[0], [1.0] + [0.0] * (DIM - 1))


def test_from_rows_empty_keeps_2d_shape_and_float32() -> None:
    idx = CatalogIndex.from_rows([])
    assert len(idx) == 0
    assert idx.emb_raw.shape == (0, DIM)
    assert idx.emb_ctx.shape == (0, DIM)
    assert idx.emb_centered.shape == (0, DIM)
    assert idx.emb_ctx.dtype == np.float32
    assert (idx.emb_ctx @ np.ones(DIM, dtype=np.float32)).shape == (0,)


def test_load_paginates_all_rows() -> None:
    all_rows = [_row("a"), _row("b"), _row("c")]

    class Result:
        def __init__(self, data: list[dict]) -> None:
            self.data = data

    class Table:
        def __init__(self) -> None:
            self._start = 0
            self._end = 0

        def select(self, *cols: str) -> "Table":
            return self

        def order(self, col: str) -> "Table":
            assert col == "id"
            return self

        def range(self, start: int, end: int) -> "Table":
            self._start = start
            self._end = end
            return self

        def execute(self) -> Result:
            return Result(all_rows[self._start : self._end + 1])

    class Client:
        def table(self, name: str) -> Table:
            assert name == "products"
            return Table()

    idx = CatalogIndex.load(Client(), page_size=2)
    assert idx.ids == ["a", "b", "c"]
    assert idx.emb_ctx.shape == (3, DIM)


def test_empty_index() -> None:
    idx = CatalogIndex()
    assert len(idx) == 0
    assert idx.emb_ctx.shape == (0, DIM)
    assert idx.emb_ctx.dtype == np.float32


def test_dim_matches_embedder() -> None:
    from pipelines.embedder import DIM as EMBED_DIM

    assert DIM == EMBED_DIM

"""In-RAM catalog index loaded from Supabase at startup (FastAPI lifespan)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from supabase import Client

# Must match pipelines.embedder.DIM; pipelines/ is not shipped to the host.
DIM = 768


def _parse_vectors(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([json.loads(r[key]) for r in rows], dtype=np.float64)


@dataclass
class CatalogIndex:
    ids: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    prices: list[float] = field(default_factory=list)
    emb_raw: np.ndarray = field(default_factory=lambda: np.empty((0, DIM)))
    emb_ctx: np.ndarray = field(default_factory=lambda: np.empty((0, DIM)))
    emb_centered: np.ndarray = field(default_factory=lambda: np.empty((0, DIM)))

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_rows(cls, rows: list[dict]) -> CatalogIndex:
        return cls(
            ids=[r["id"] for r in rows],
            names=[r["name"] for r in rows],
            categories=[r["category"] for r in rows],
            prices=[float(r["price"]) for r in rows],
            emb_raw=_parse_vectors(rows, "emb_raw"),
            emb_ctx=_parse_vectors(rows, "emb_ctx"),
            emb_centered=_parse_vectors(rows, "emb_centered"),
        )

    @classmethod
    def load(cls, client: Client) -> CatalogIndex:
        rows = (
            client.table("products")
            .select("id,name,category,price,emb_raw,emb_ctx,emb_centered")
            .execute()
            .data
        )
        return cls.from_rows(rows)

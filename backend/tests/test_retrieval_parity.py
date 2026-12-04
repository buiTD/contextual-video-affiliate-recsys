"""Live parity: in-RAM soft 20+10 union vs SQL RPC arms. Skipped without Supabase env."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.services.catalog_index import CatalogIndex
from app.services.retrieval import soft_candidates

pytestmark = pytest.mark.skipif(
    not os.environ.get("SUPABASE_URL"), reason="needs live Supabase + local artifacts"
)


def test_soft_union_matches_sql_arms() -> None:
    from pipelines.crawlers.product_loader import load_and_validate_products
    from pipelines.crawlers.script_loader import load_curated_scripts

    from app.core.database import service_client

    root = Path(__file__).resolve().parents[2]
    proc = root / "data" / "processed"
    products = load_and_validate_products(root / "data" / "raw" / "products_raw.json")
    scripts = load_curated_scripts(root / "data" / "raw" / "scripts_raw.json")
    ids = [p.id for p in products]
    cats = [p.category for p in products]
    emb_ctx = np.load(proc / "product_emb_ctx.npy")
    script_emb = np.load(proc / "script_emb.npy")
    index = CatalogIndex(ids=ids, categories=cats, emb_ctx=emb_ctx)
    client = service_client()
    feed = [i for i, s in enumerate(scripts) if s.split == "feed"][:3]
    for i in feed:
        q = script_emb[i]
        cat = scripts[i].category
        got = [ids[j] for j in soft_candidates(index, q, cat)]
        lit = json.dumps(q.astype(np.float32).tolist())
        arm_in = (
            client.rpc(
                "match_products", {"query_emb": lit, "match_count": 20, "filter_category": cat}
            )
            .execute()
            .data
        )
        arm_out = (
            client.rpc(
                "match_products", {"query_emb": lit, "match_count": 10, "exclude_category": cat}
            )
            .execute()
            .data
        )
        want = [r["item_id"] for r in arm_in] + [r["item_id"] for r in arm_out]
        assert got == want, scripts[i].id

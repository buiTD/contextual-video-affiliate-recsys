"""Feed endpoint: soft retrieval -> hybrid score -> MMR -> impression log with pi_0."""

from __future__ import annotations

import json
import time
import uuid
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.database import service_client
from app.core.security import user_claims
from app.schemas.feed_schema import FeedRequest, FeedResponse, ProductCard
from app.services.reranker import compute_hybrid_scores, mmr_diversify
from app.services.retrieval import soft_candidates
from app.services.user_profile import personalization

router = APIRouter()


def _vec(raw: str | None) -> np.ndarray | None:
    return None if raw is None else np.asarray(json.loads(raw), dtype=np.float64)


@router.post("/feed", response_model=FeedResponse)
def feed(
    body: FeedRequest, request: Request, claims: Annotated[dict, Depends(user_claims)]
) -> FeedResponse:
    catalog = request.app.state.catalog
    if len(catalog) == 0:
        raise HTTPException(status_code=503, detail="catalog not loaded")
    svc = service_client()
    res = (
        svc.table("scripts")
        .select("id,category,emb_query,recommended_categories,bridge_copy")
        .eq("id", body.script_id)
        .maybe_single()
        .execute()
    )
    if res is None:
        raise HTTPException(status_code=404, detail="unknown script")
    script = res.data
    query = np.asarray(json.loads(script["emb_query"]), dtype=np.float32)
    t0 = time.perf_counter()
    cand = soft_candidates(catalog, query, script["category"])
    request.state.stages["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    weights = {w["category"]: w["weight"] for w in script["recommended_categories"] or []}
    affinity = np.asarray([weights.get(catalog.categories[i], 0.0) for i in cand])
    counters = {
        r["id"]: r
        for r in svc.table("products")
        .select("id,n_impr,n_dislike")
        .in_("id", [catalog.ids[i] for i in cand])
        .execute()
        .data
    }
    uid = claims["sub"]
    request.state.user_id = uid
    prow = (
        svc.table("user_profiles")
        .select("pos_vec,neg_vec,n_events")
        .eq("user_id", uid)
        .maybe_single()
        .execute()
    )
    pers = None
    n_u = 0
    if prow is not None:
        n_u = prow.data["n_events"]
        pers = personalization(
            _vec(prow.data["pos_vec"]), _vec(prow.data["neg_vec"]), catalog.emb_centered[cand]
        )
    t0 = time.perf_counter()
    scores = compute_hybrid_scores(
        catalog.emb_ctx[cand] @ query,
        pers,
        n_u,
        affinity,
        np.asarray([counters[catalog.ids[i]]["n_dislike"] for i in cand]),
        np.asarray([counters[catalog.ids[i]]["n_impr"] for i in cand]),
    )
    request.state.stages["score_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    t0 = time.perf_counter()
    order, props = mmr_diversify(scores, catalog.emb_centered[cand])
    request.state.stages["mmr_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    svc.table("impressions").insert(
        [
            {
                "request_id": request_id,
                "user_id": uid,
                "script_id": script["id"],
                "item_id": catalog.ids[cand[j]],
                "position": slot + 1,
                "propensity": props[slot],
            }
            for slot, j in enumerate(order)
        ]
    ).execute()
    request.state.stages["log_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    items = [
        ProductCard(
            id=catalog.ids[cand[j]],
            name=catalog.names[cand[j]],
            category=catalog.categories[cand[j]],
            price=catalog.prices[cand[j]],
            score=float(scores[j]),
            bridge_copy=script["bridge_copy"] or "",
        )
        for j in order
    ]
    return FeedResponse(request_id=request_id, script_id=script["id"], items=items)

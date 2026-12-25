"""Feedback endpoint: idempotent RPC log; profile EMA updates only on first log."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from postgrest.exceptions import APIError

from app.core.database import service_client
from app.core.security import user_claims
from app.schemas.feed_schema import FeedbackRequest
from app.services.user_profile import apply_event

router = APIRouter()


@router.post("/feedback")
def feedback(
    body: FeedbackRequest, request: Request, claims: Annotated[dict, Depends(user_claims)]
) -> dict:
    svc = service_client()
    uid = claims["sub"]
    request.state.user_id = uid
    try:
        logged = (
            svc.rpc(
                "record_feedback",
                {
                    "p_request_id": str(body.request_id),
                    "p_item_id": body.item_id,
                    "p_action": body.action,
                    "p_user_id": uid,
                },
            )
            .execute()
            .data
        )
    except APIError as exc:
        if "no impression" in str(exc):
            raise HTTPException(status_code=409, detail="no impression for request/item") from exc
        if "owner mismatch" in str(exc):
            raise HTTPException(
                status_code=403, detail="impression belongs to another user"
            ) from exc
        raise
    if logged:
        catalog = request.app.state.catalog
        idx = next((i for i, pid in enumerate(catalog.ids) if pid == body.item_id), None)
        if idx is None:
            raise HTTPException(status_code=503, detail="catalog not loaded")
        try:
            apply_event(svc, uid, catalog.emb_centered[idx], body.action)
        except (APIError, RuntimeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="event logged but profile update failed; replay repairs",
            ) from exc
    return {"logged": bool(logged)}

"""Live checks for the atomic dual-EMA profile RPC. Skipped without Supabase env."""

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pytest
from supabase import create_client

from app.core.database import service_client
from app.services.user_profile import apply_event, ema_update

pytestmark = pytest.mark.skipif(
    not os.environ.get("SUPABASE_URL"), reason="needs live Supabase + local artifacts"
)


def test_profile_events_match_python_ema_and_anon_blocked() -> None:
    svc = service_client()
    anon = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])
    root = Path(__file__).resolve().parents[2]
    centered = np.load(root / "data" / "processed" / "product_emb_centered.npy")
    email = f"n13-probe-{uuid.uuid4().hex[:8]}@example.com"
    created = svc.auth.admin.create_user(
        {"email": email, "password": uuid.uuid4().hex + "Aa1!", "email_confirm": True}
    )
    uid = created.user.id
    try:
        pos = neg = None
        for i, action in enumerate(["like", "click", "dislike"]):
            vec = centered[i]
            pos, neg = ema_update(pos, neg, vec, action)
            assert apply_event(svc, uid, vec, action) == i + 1
        row = (
            svc.table("user_profiles")
            .select("pos_vec,neg_vec,n_events,mean_version")
            .eq("user_id", uid)
            .single()
            .execute()
            .data
        )
        assert row["n_events"] == 3
        assert row["mean_version"] == 1
        assert np.allclose(json.loads(row["pos_vec"]), pos, atol=1e-6)
        assert np.allclose(json.loads(row["neg_vec"]), neg, atol=1e-6)
        with pytest.raises(Exception, match="42501"):
            anon.rpc(
                "update_profile_atomic",
                {
                    "p_user_id": uid,
                    "p_pos": None,
                    "p_neg": None,
                    "p_n_events": 99,
                    "p_mean_version": 1,
                },
            ).execute()
    finally:
        svc.auth.admin.delete_user(uid)


def test_concurrent_events_do_not_lose_updates() -> None:
    from concurrent.futures import ThreadPoolExecutor

    svc = service_client()
    root = Path(__file__).resolve().parents[2]
    centered = np.load(root / "data" / "processed" / "product_emb_centered.npy")
    email = f"n13-race-{uuid.uuid4().hex[:8]}@example.com"
    created = svc.auth.admin.create_user(
        {"email": email, "password": uuid.uuid4().hex + "Aa1!", "email_confirm": True}
    )
    uid = created.user.id
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda i: apply_event(svc, uid, centered[i], "like"), range(6)))
        row = (
            svc.table("user_profiles").select("n_events").eq("user_id", uid).single().execute().data
        )
        assert row["n_events"] == 6
    finally:
        svc.auth.admin.delete_user(uid)

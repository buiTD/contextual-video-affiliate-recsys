"""Live end-to-end: /feed -> /feedback -> profile, with real anon JWT. Skipped without env."""

import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from supabase import create_client

from app.core.database import service_client
from app.main import app

pytestmark = pytest.mark.skipif(
    not os.environ.get("SUPABASE_URL"), reason="needs live Supabase + loaded catalog"
)


def test_feed_feedback_profile_end_to_end() -> None:
    svc = service_client()
    anon = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])
    session = anon.auth.sign_in_anonymously()
    uid = session.user.id
    headers = {"Authorization": f"Bearer {session.session.access_token}"}
    rid = None
    try:
        with TestClient(app) as client:
            resp = client.post("/feed", json={"script_id": "book-00"}, headers=headers)
            assert resp.status_code == 200
            body = resp.json()
            rid = body["request_id"]
            items = body["items"]
            assert len(items) == 5
            first = client.post(
                "/feedback",
                json={"request_id": rid, "item_id": items[0]["id"], "action": "like"},
                headers=headers,
            )
            assert first.json() == {"logged": True}
            replay = client.post(
                "/feedback",
                json={"request_id": rid, "item_id": items[0]["id"], "action": "like"},
                headers=headers,
            )
            assert replay.json() == {"logged": False}
            orphan = client.post(
                "/feedback",
                json={"request_id": str(uuid4()), "item_id": items[0]["id"], "action": "click"},
                headers=headers,
            )
            assert orphan.status_code == 409
        row = (
            svc.table("user_profiles").select("n_events").eq("user_id", uid).single().execute().data
        )
        assert row["n_events"] == 1
    finally:
        if rid:
            svc.table("interaction_logs").delete().eq("request_id", rid).execute()
            svc.table("impressions").delete().eq("request_id", rid).execute()
        svc.auth.admin.delete_user(uid)

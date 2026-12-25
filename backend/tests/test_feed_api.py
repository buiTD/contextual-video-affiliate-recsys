"""Offline API tests for /feed and /feedback with a fake Supabase client."""

import json
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from postgrest.exceptions import APIError

from app import main as main_mod
from app.core import security
from app.main import app
from app.routers import feed as feed_mod
from app.routers import feedback as feedback_mod
from app.services.catalog_index import DIM, CatalogIndex

UID = "11111111-1111-1111-1111-111111111111"
AUTH = {"Authorization": "Bearer fake-token"}


def _catalog() -> CatalogIndex:
    emb = np.eye(6, DIM, dtype=np.float32)
    return CatalogIndex(
        ids=[f"p{i}" for i in range(6)],
        names=[f"Product {i}" for i in range(6)],
        categories=["book"] * 3 + ["tech"] * 3,
        prices=[10.0] * 6,
        emb_ctx=emb,
        emb_centered=emb,
    )


SCRIPT = {
    "id": "book-00",
    "category": "book",
    "emb_query": json.dumps([1.0] + [0.0] * (DIM - 1)),
    "recommended_categories": [{"category": "book", "weight": 0.9}],
    "bridge_copy": "cau noi",
}


class _Res:
    def __init__(self, data: object) -> None:
        self.data = data


class _Query:
    def __init__(self, svc: "FakeSvc", name: str) -> None:
        self.svc = svc
        self.name = name

    def select(self, *cols: str) -> "_Query":
        return self

    def eq(self, *args: object) -> "_Query":
        return self

    def in_(self, *args: object) -> "_Query":
        return self

    def maybe_single(self) -> "_Query":
        return self

    def insert(self, rows: list[dict]) -> "_Query":
        self.svc.inserted.append(rows)
        return self

    def execute(self) -> _Res | None:
        if self.name == "scripts":
            return None if self.svc.script is None else _Res(self.svc.script)
        if self.name == "user_profiles":
            return None if self.svc.profile is None else _Res(self.svc.profile)
        if self.name == "products":
            return _Res([{"id": pid, "n_impr": 0, "n_dislike": 0} for pid in self.svc.catalog.ids])
        return _Res(None)


class _Rpc:
    def __init__(self, eff: object) -> None:
        self._eff = eff

    def execute(self) -> _Res:
        if isinstance(self._eff, Exception):
            raise self._eff
        return _Res(self._eff)


class FakeSvc:
    def __init__(self, catalog: CatalogIndex, rpc_effects: list[object]) -> None:
        self.catalog = catalog
        self.script: dict | None = SCRIPT
        self.profile: dict | None = None
        self.effects = list(rpc_effects)
        self.inserted: list[list[dict]] = []
        self.rpc_calls: list[dict] = []

    def table(self, name: str) -> _Query:
        return _Query(self, name)

    def rpc(self, name: str, args: dict) -> _Rpc:
        assert name == "record_feedback"
        self.rpc_calls.append(args)
        return _Rpc(self.effects.pop(0))


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    catalog = _catalog()

    class _Stub:
        def __new__(cls) -> CatalogIndex:
            return catalog

        @classmethod
        def load(cls, client: object) -> CatalogIndex:
            return catalog

    monkeypatch.setattr(main_mod, "CatalogIndex", _Stub)
    monkeypatch.setattr(security, "verify_token", lambda token: {"sub": UID})
    svc = FakeSvc(catalog, [True])
    monkeypatch.setattr(feed_mod, "service_client", lambda: svc)
    monkeypatch.setattr(feedback_mod, "service_client", lambda: svc)
    applied: list[tuple] = []
    monkeypatch.setattr(feedback_mod, "apply_event", lambda *a: applied.append(a) or 1)
    with TestClient(app) as client:
        yield client, svc, applied


def test_feed_returns_five_cards_and_logs_impressions(env) -> None:
    client, svc, _ = env
    resp = client.post("/feed", json={"script_id": "book-00"}, headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) == 5
    UUID(body["request_id"])
    rows = svc.inserted[0]
    assert [r["position"] for r in rows] == [1, 2, 3, 4, 5]
    assert all(r["request_id"] == body["request_id"] for r in rows)
    assert [r["propensity"] for r in rows[:4]] == [1.0] * 4
    assert 0 < rows[4]["propensity"] <= 1
    assert all(r["user_id"] == UID for r in rows)


def test_feed_with_profile_uses_personalization(env) -> None:
    client, svc, _ = env
    svc.profile = {
        "pos_vec": json.dumps([1.0] + [0.0] * (DIM - 1)),
        "neg_vec": None,
        "n_events": 3,
    }
    resp = client.post("/feed", json={"script_id": "book-00"}, headers=AUTH)
    assert resp.status_code == 200
    assert len(resp.json()["items"]) == 5


def test_feed_unknown_script_404(env) -> None:
    client, svc, _ = env
    svc.script = None
    resp = client.post("/feed", json={"script_id": "nope"}, headers=AUTH)
    assert resp.status_code == 404


def test_feed_requires_bearer(env) -> None:
    client, _, _ = env
    resp = client.post("/feed", json={"script_id": "book-00"})
    assert resp.status_code == 401


def test_feedback_first_log_updates_profile(env) -> None:
    client, svc, applied = env
    resp = client.post(
        "/feedback",
        json={"request_id": UID, "item_id": "p0", "action": "like"},
        headers=AUTH,
    )
    assert resp.status_code == 200
    assert resp.json() == {"logged": True}
    assert len(applied) == 1
    assert svc.rpc_calls[0]["p_user_id"] == UID


def test_feedback_replay_skips_profile(env) -> None:
    client, svc, applied = env
    svc.effects = [False]
    resp = client.post(
        "/feedback",
        json={"request_id": UID, "item_id": "p0", "action": "like"},
        headers=AUTH,
    )
    assert resp.json() == {"logged": False}
    assert applied == []


def test_feedback_without_impression_409(env) -> None:
    client, svc, _ = env
    svc.effects = [APIError({"message": "no impression for request x and item p0"})]
    resp = client.post(
        "/feedback",
        json={"request_id": UID, "item_id": "p0", "action": "like"},
        headers=AUTH,
    )
    assert resp.status_code == 409


def test_feedback_owner_mismatch_403(env) -> None:
    client, svc, _ = env
    svc.effects = [APIError({"message": "impression owner mismatch for request x"})]
    resp = client.post(
        "/feedback",
        json={"request_id": UID, "item_id": "p0", "action": "like"},
        headers=AUTH,
    )
    assert resp.status_code == 403


def test_feedback_profile_failure_503(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _, _ = env

    def boom(*args: object) -> int:
        raise RuntimeError("conflicts exceeded")

    monkeypatch.setattr(feedback_mod, "apply_event", boom)
    resp = client.post(
        "/feedback",
        json={"request_id": UID, "item_id": "p0", "action": "like"},
        headers=AUTH,
    )
    assert resp.status_code == 503
    assert "replay repairs" in resp.json()["detail"]


def test_feed_empty_catalog_503(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Empty:
        def __new__(cls) -> CatalogIndex:
            return CatalogIndex()

        @classmethod
        def load(cls, client: object) -> CatalogIndex:
            return CatalogIndex()

    monkeypatch.setattr(main_mod, "CatalogIndex", _Empty)
    monkeypatch.setattr(security, "verify_token", lambda token: {"sub": UID})
    with TestClient(app) as client:
        resp = client.post("/feed", json={"script_id": "book-00"}, headers=AUTH)
    assert resp.status_code == 503

"""Offline tests for telemetry middleware and monitoring aggregates."""

import pytest
from fastapi.testclient import TestClient

from app import main as main_mod
from app.core import security
from app.main import app
from app.middlewares import telemetry as telemetry_mod
from app.routers import feed as feed_mod
from app.routers import monitoring as monitoring_mod
from tests.test_feed_api import AUTH, UID, FakeSvc, _catalog


class _Res:
    def __init__(self, data: object) -> None:
        self.data = data


class _TQuery:
    def __init__(self, svc: "TelemetryFake") -> None:
        self.svc = svc
        self.pending: list[dict] | None = None

    def select(self, *cols: str) -> "_TQuery":
        return self

    def order(self, *args: object, **kwargs: object) -> "_TQuery":
        return self

    def limit(self, n: int) -> "_TQuery":
        return self

    def insert(self, rows: dict | list[dict]) -> "_TQuery":
        self.pending = rows if isinstance(rows, list) else [rows]
        return self

    def execute(self) -> _Res:
        if self.pending is not None:
            if self.svc.fail_insert:
                raise RuntimeError("telemetry down")
            self.svc.inserted.extend(self.pending)
            return _Res(None)
        return _Res(self.svc.rows)


class TelemetryFake:
    def __init__(self, rows: list[dict] | None = None, fail_insert: bool = False) -> None:
        self.rows = rows or []
        self.inserted: list[dict] = []
        self.fail_insert = fail_insert

    def table(self, name: str) -> _TQuery:
        assert name == "request_telemetry"
        return _TQuery(self)


@pytest.fixture
def tele(monkeypatch: pytest.MonkeyPatch) -> TelemetryFake:
    fake = TelemetryFake()
    monkeypatch.setattr(telemetry_mod, "_cold", True)
    monkeypatch.setattr(telemetry_mod, "service_client", lambda: fake)
    return fake


def test_middleware_logs_total_and_cold_once(tele: TelemetryFake) -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
    assert len(tele.inserted) == 2
    assert tele.inserted[0]["cold_start"] is True
    assert tele.inserted[1]["cold_start"] is False
    assert tele.inserted[0]["stage_ms"]["total_ms"] > 0
    assert tele.inserted[0]["endpoint"] == "/health"


def test_telemetry_failure_does_not_break_serving(tele: TelemetryFake) -> None:
    tele.fail_insert = True
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_feed_stages_recorded(tele: TelemetryFake, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _catalog()

    class _Stub:
        def __new__(cls):
            return catalog

        @classmethod
        def load(cls, client: object):
            return catalog

    monkeypatch.setattr(main_mod, "CatalogIndex", _Stub)
    monkeypatch.setattr(security, "verify_token", lambda token: {"sub": UID})
    monkeypatch.setattr(feed_mod, "service_client", lambda: FakeSvc(catalog, [True]))
    with TestClient(app) as client:
        resp = client.post("/feed", json={"script_id": "book-00"}, headers=AUTH)
    assert resp.status_code == 200
    stages = tele.inserted[-1]["stage_ms"]
    for key in ("retrieval_ms", "score_ms", "mmr_ms", "log_ms", "total_ms"):
        assert key in stages
    assert tele.inserted[-1]["user_id"] == UID


def _row(total: float, cold: bool = False, tokens: int = 0, cost: float = 0.0) -> dict:
    return {
        "stage_ms": {"total_ms": total},
        "cold_start": cold,
        "thinking_tokens": tokens,
        "shadow_cost_usd": cost,
    }


def test_monitoring_percentiles_and_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = TelemetryFake(
        rows=[
            _row(10.0, cold=True, tokens=1, cost=0.1),
            _row(20.0, tokens=2, cost=0.2),
            _row(30.0),
            _row(40.0),
        ]
    )
    monkeypatch.setattr(monitoring_mod, "service_client", lambda: fake)
    with TestClient(app) as client:
        body = client.get("/monitoring/telemetry").json()
    assert body["requests"] == 4
    assert body["latency"]["p50_ms"] == pytest.approx(25.0)
    assert body["latency"]["p95_ms"] == pytest.approx(38.5)
    assert body["latency"]["cold_start_count"] == 1
    assert body["thinking_tokens"] == 3
    assert body["shadow_cost_usd"] == pytest.approx(0.3)


def test_monitoring_empty_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(monitoring_mod, "service_client", lambda: TelemetryFake())
    with TestClient(app) as client:
        body = client.get("/monitoring/telemetry").json()
    assert body == {
        "latency": {"p50_ms": 0.0, "p95_ms": 0.0, "cold_start_count": 0},
        "shadow_cost_usd": 0.0,
        "thinking_tokens": 0,
        "requests": 0,
    }

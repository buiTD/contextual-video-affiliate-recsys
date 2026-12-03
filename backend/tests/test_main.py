"""Unit tests for the FastAPI entrypoint, lifespan, and proxy/TLS helpers."""

from fastapi.testclient import TestClient

from app.core import database
from app.main import app, settings
from app.services.catalog_index import CatalogIndex


def test_health_with_empty_supabase_settings(monkeypatch) -> None:
    monkeypatch.setattr(settings, "supabase_url", "")
    monkeypatch.setattr(settings, "supabase_service_role_key", "")
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": app.version, "catalog": 0}


def test_lifespan_loads_catalog_when_configured(monkeypatch) -> None:
    monkeypatch.setattr(settings, "supabase_url", "https://example.supabase.co")
    monkeypatch.setattr(settings, "supabase_service_role_key", "svc-key")
    monkeypatch.setattr(database, "service_client", lambda: object())
    monkeypatch.setattr(
        CatalogIndex,
        "load",
        classmethod(lambda cls, client: cls(ids=["a", "b"])),
    )
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["catalog"] == 2


def test_strip_ipv6_no_proxy_preserves_other_hosts(monkeypatch) -> None:
    monkeypatch.setenv("NO_PROXY", "localhost,[::1],supabase.co")
    database._strip_ipv6_no_proxy()
    assert database.os.environ["NO_PROXY"] == "localhost,supabase.co"
    monkeypatch.setenv("NO_PROXY", "[::1]")
    database._strip_ipv6_no_proxy()
    assert "NO_PROXY" not in database.os.environ

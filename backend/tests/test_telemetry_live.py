"""Live telemetry check: middleware row + monitoring aggregate. Skipped without env."""

import os
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from app.core.database import service_client
from app.main import app

pytestmark = pytest.mark.skipif(not os.environ.get("SUPABASE_URL"), reason="needs live Supabase")


def test_telemetry_row_and_monitoring_live() -> None:
    start = datetime.now(UTC).isoformat()
    svc = service_client()
    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            body = client.get("/monitoring/telemetry").json()
        assert body["requests"] >= 1
        assert body["latency"]["p50_ms"] >= 0
    finally:
        svc.table("request_telemetry").delete().gte("created_at", start).execute()

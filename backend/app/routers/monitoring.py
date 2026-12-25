"""Monitoring endpoint: latency percentiles and cost aggregates.

Window = latest 1000 requests, not all time; the N25 dashboard must label it.
"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter

from app.core.database import service_client
from app.schemas.telemetry_schema import LatencyStats, TelemetryStats

router = APIRouter()


@router.get("/monitoring/telemetry", response_model=TelemetryStats)
def telemetry_stats() -> TelemetryStats:
    rows = (
        service_client()
        .table("request_telemetry")
        .select("stage_ms,cold_start,thinking_tokens,shadow_cost_usd")
        .order("created_at", desc=True)
        .limit(1000)
        .execute()
        .data
    )
    latency = LatencyStats()
    totals = [r["stage_ms"].get("total_ms", 0.0) for r in rows]
    if totals:
        latency.p50_ms = float(np.percentile(totals, 50))
        latency.p95_ms = float(np.percentile(totals, 95))
    latency.cold_start_count = sum(1 for r in rows if r["cold_start"])
    return TelemetryStats(
        latency=latency,
        shadow_cost_usd=sum(float(r["shadow_cost_usd"]) for r in rows),
        thinking_tokens=sum(r["thinking_tokens"] for r in rows),
        requests=len(rows),
    )

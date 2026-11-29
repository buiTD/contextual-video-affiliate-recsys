"""Telemetry stats schemas (Pydantic v2)."""

from pydantic import BaseModel


class LatencyStats(BaseModel):
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    cold_start_count: int = 0


class TelemetryStats(BaseModel):
    latency: LatencyStats = LatencyStats()
    shadow_cost_usd: float = 0.0
    thinking_tokens: int = 0
    requests: int = 0

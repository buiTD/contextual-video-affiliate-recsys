"""Per-request telemetry: stage timings, cold-start flag, zero-LLM cost. Never breaks serving."""

from __future__ import annotations

import logging
import time
import uuid

from starlette.background import BackgroundTask
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.database import service_client

logger = logging.getLogger(__name__)
_cold = True


def _write(row: dict) -> None:
    try:
        service_client().table("request_telemetry").insert(row).execute()
    except Exception:
        # Observability must never take down serving; loss is visible in logs.
        logger.warning("telemetry insert failed for %s", row["endpoint"], exc_info=True)


class TelemetryMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        global _cold
        request.state.stages = {}
        request.state.telemetry_id = str(uuid.uuid4())
        cold = _cold
        _cold = False
        t0 = time.perf_counter()
        response = await call_next(request)
        stages = dict(request.state.stages)
        # Server processing time only; the telemetry write runs after the response.
        stages["total_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        response.background = BackgroundTask(
            _write,
            {
                "request_id": request.state.telemetry_id,
                "endpoint": request.url.path,
                "user_id": getattr(request.state, "user_id", None),
                "stage_ms": stages,
                "cold_start": cold,
                "thinking_tokens": 0,
                "shadow_cost_usd": 0.0,
            },
        )
        return response

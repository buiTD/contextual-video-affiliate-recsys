"""Sandbox request/response schemas (Pydantic v2)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SandboxRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2000)


class SandboxResponse(BaseModel):
    cache_state: Literal["hit_exact", "hit_semantic", "miss", "degraded"]
    dominant_mood: str = ""
    latent_needs: list[str] = []
    bridge_copy: str = ""
    latency_ms: float = 0.0

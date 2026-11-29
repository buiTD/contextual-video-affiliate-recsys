"""Supabase clients: service_role for backend writes, anon for public reads."""

from __future__ import annotations

import os

import truststore
from supabase import Client, create_client

from app.core.config import settings

# corporate MITM CA lives in the OS trust store, not certifi
truststore.inject_into_ssl()
# env NO_PROXY may contain "[::1]" which supabase's httpx mis-parses; normalize it
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

_service: Client | None = None


def service_client() -> Client:
    """Singleton privileged client; bypasses RLS, backend-only."""
    global _service
    if _service is None:
        _service = create_client(settings.supabase_url, settings.supabase_service_role_key)
    return _service


def anon_client() -> Client:
    """Public-read client subject to RLS."""
    return create_client(settings.supabase_url, settings.supabase_anon_key)

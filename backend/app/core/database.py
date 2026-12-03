"""Supabase privileged client: service_role for backend reads and writes."""

from __future__ import annotations

import os

import truststore
from supabase import Client, create_client

from app.core.config import settings


def _strip_ipv6_no_proxy() -> None:
    """Remove bare '[::1]' tokens from NO_PROXY/no_proxy without overwriting other hosts."""
    for var in [k for k in list(os.environ) if k.lower() == "no_proxy"]:
        raw = os.environ.get(var, "")
        parts = [p.strip() for p in raw.split(",") if p.strip() and p.strip() != "[::1]"]
        if parts:
            os.environ[var] = ",".join(parts)
        else:
            os.environ.pop(var, None)


# corporate MITM CA lives in the OS trust store, not certifi
truststore.inject_into_ssl()
# env NO_PROXY may contain "[::1]" which supabase's httpx mis-parses; strip only that token
_strip_ipv6_no_proxy()

_service: Client | None = None


def service_client() -> Client:
    """Singleton privileged client; bypasses RLS, backend-only."""
    global _service
    if _service is None:
        _service = create_client(settings.supabase_url, settings.supabase_service_role_key)
    return _service

"""Shared TLS and proxy helpers for offline pipeline scripts."""

from __future__ import annotations

import os
import ssl

import truststore

# Corporate MITM CA lives in the OS trust store, not certifi.
SSL_CTX = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def strip_ipv6_no_proxy() -> None:
    """Remove bare '[::1]' tokens from NO_PROXY/no_proxy without overwriting other hosts."""
    for var in [k for k in list(os.environ) if k.lower() == "no_proxy"]:
        raw = os.environ.get(var, "")
        parts = [p.strip() for p in raw.split(",") if p.strip() and p.strip() != "[::1]"]
        if parts:
            os.environ[var] = ",".join(parts)
        else:
            os.environ.pop(var, None)


def configure_tls() -> None:
    """Inject OS trust store into ssl and normalize NO_PROXY for httpx/supabase."""
    truststore.inject_into_ssl()
    strip_ipv6_no_proxy()

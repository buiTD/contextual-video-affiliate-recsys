"""Stateless Supabase JWT verification: cached JWKS, ES256/RS256, iss/aud/exp checks."""

from __future__ import annotations

import ssl
import time
from typing import Annotated

import httpx
import jwt
import truststore
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

_JWKS_TTL = 300.0
_ROTATION_COOLDOWN = 30.0
_SSL_CTX = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
_bearer = HTTPBearer(auto_error=False)
_cache: dict = {"keys": {}, "at": 0.0, "rot_at": float("-inf")}


class AuthError(Exception):
    """Missing, malformed, expired, or wrongly signed/issued token."""


def _issuer() -> str:
    return settings.supabase_url.rstrip("/") + "/auth/v1"


def _fetch_keys() -> dict:
    resp = httpx.get(
        _issuer() + "/.well-known/jwks.json", timeout=10, trust_env=False, verify=_SSL_CTX
    )
    resp.raise_for_status()
    return {k["kid"]: k for k in resp.json()["keys"]}


def _key_for(kid: str) -> dict:
    now = time.monotonic()
    if not _cache["keys"] or now - _cache["at"] > _JWKS_TTL:
        _cache["keys"] = _fetch_keys()
        _cache["at"] = now
    if kid not in _cache["keys"] and now - _cache["rot_at"] > _ROTATION_COOLDOWN:
        _cache["keys"] = _fetch_keys()
        _cache["at"] = now
        _cache["rot_at"] = now
    if kid not in _cache["keys"]:
        raise AuthError(f"unknown kid: {kid}")
    return _cache["keys"][kid]


def verify_token(token: str) -> dict:
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise AuthError("malformed token") from exc
    kid = header.get("kid")
    if not kid:
        raise AuthError("missing kid")
    key = jwt.PyJWK.from_dict(_key_for(kid)).key
    try:
        return jwt.decode(
            token,
            key,
            algorithms=["ES256", "RS256"],
            audience="authenticated",
            issuer=_issuer(),
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(str(exc)) from exc


def user_claims(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None,
) -> dict:
    if creds is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    try:
        return verify_token(creds.credentials)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except (httpx.HTTPError, jwt.PyJWTError) as exc:
        raise HTTPException(status_code=503, detail="auth provider unavailable") from exc

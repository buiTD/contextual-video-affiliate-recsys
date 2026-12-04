"""Unit tests for stateless JWKS verification (no network)."""

import base64
import time

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.core import security
from app.core.config import settings

_ISS = "https://test.supabase.co/auth/v1"


def _b64url_int(value: int) -> str:
    return base64.urlsafe_b64encode(value.to_bytes(32, "big")).rstrip(b"=").decode()


def _pair() -> tuple[bytes, dict]:
    priv = ec.generate_private_key(ec.SECP256R1())
    nums = priv.public_key().public_numbers()
    jwk = {
        "kty": "EC",
        "crv": "P-256",
        "alg": "ES256",
        "use": "sig",
        "kid": "test-kid",
        "x": _b64url_int(nums.x),
        "y": _b64url_int(nums.y),
    }
    return priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()), jwk


def _claims(**overrides) -> dict:
    base = {"sub": "u1", "aud": "authenticated", "iss": _ISS, "exp": int(time.time()) + 3600}
    base.update(overrides)
    return base


def _token(pem: bytes, kid: str = "test-kid", **overrides) -> str:
    return jwt.encode(_claims(**overrides), pem, algorithm="ES256", headers={"kid": kid})


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "supabase_url", "https://test.supabase.co")
    security._cache.update({"keys": {}, "at": 0.0, "rot_at": float("-inf")})
    yield
    security._cache.update({"keys": {}, "at": 0.0, "rot_at": float("-inf")})


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> bytes:
    pem, jwk = _pair()
    monkeypatch.setattr(security, "_fetch_keys", lambda: {"test-kid": jwk})
    return pem


def test_valid_token_returns_claims(keys: bytes) -> None:
    assert security.verify_token(_token(keys))["sub"] == "u1"


def test_malformed_token_rejected(keys: bytes) -> None:
    with pytest.raises(security.AuthError, match="malformed"):
        security.verify_token("not-a-jwt")


def test_expired_token_rejected(keys: bytes) -> None:
    with pytest.raises(security.AuthError):
        security.verify_token(_token(keys, exp=int(time.time()) - 10))


def test_wrong_audience_rejected(keys: bytes) -> None:
    with pytest.raises(security.AuthError):
        security.verify_token(_token(keys, aud="anon"))


def test_wrong_issuer_rejected(keys: bytes) -> None:
    with pytest.raises(security.AuthError):
        security.verify_token(_token(keys, iss="https://evil.example/auth/v1"))


def test_foreign_signature_rejected(keys: bytes) -> None:
    other, _ = _pair()
    with pytest.raises(security.AuthError):
        security.verify_token(_token(other))


def test_missing_kid_rejected(keys: bytes) -> None:
    token = jwt.encode(_claims(), keys, algorithm="ES256")
    with pytest.raises(security.AuthError, match="kid"):
        security.verify_token(token)


def test_unknown_kid_refetch_once_then_cooldown(
    keys: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    inner = security._fetch_keys

    def counting() -> dict:
        calls.append(1)
        return inner()

    monkeypatch.setattr(security, "_fetch_keys", counting)
    token = _token(keys, kid="ghost")
    with pytest.raises(security.AuthError, match="unknown kid"):
        security.verify_token(token)
    assert len(calls) == 2
    with pytest.raises(security.AuthError, match="unknown kid"):
        security.verify_token(token)
    assert len(calls) == 2


def test_unknown_kid_refetches_on_fresh_boot(keys: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(security.time, "monotonic", lambda: 5.0)
    calls: list[int] = []
    inner = security._fetch_keys

    def counting() -> dict:
        calls.append(1)
        return inner()

    monkeypatch.setattr(security, "_fetch_keys", counting)
    with pytest.raises(security.AuthError, match="unknown kid"):
        security.verify_token(_token(keys, kid="ghost"))
    assert len(calls) == 2


def test_dependency_missing_credentials_401() -> None:
    with pytest.raises(HTTPException) as exc:
        security.user_claims(None)
    assert exc.value.status_code == 401


def test_dependency_valid_token(keys: bytes) -> None:
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=_token(keys))
    assert security.user_claims(creds)["sub"] == "u1"


def test_dependency_expired_token_401(keys: bytes) -> None:
    creds = HTTPAuthorizationCredentials(
        scheme="Bearer", credentials=_token(keys, exp=int(time.time()) - 1)
    )
    with pytest.raises(HTTPException) as exc:
        security.user_claims(creds)
    assert exc.value.status_code == 401


def test_token_without_exp_rejected(keys: bytes) -> None:
    claims = _claims()
    del claims["exp"]
    token = jwt.encode(claims, keys, algorithm="ES256", headers={"kid": "test-kid"})
    with pytest.raises(security.AuthError):
        security.verify_token(token)


def test_jwks_outage_maps_503(keys: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> dict:
        raise httpx.ConnectError("auth down")

    monkeypatch.setattr(security, "_fetch_keys", boom)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=_token(keys))
    with pytest.raises(HTTPException) as exc:
        security.user_claims(creds)
    assert exc.value.status_code == 503


def test_malformed_jwks_maps_503(keys: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(security, "_fetch_keys", lambda: {"test-kid": {"kty": "EC"}})
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=_token(keys))
    with pytest.raises(HTTPException) as exc:
        security.user_claims(creds)
    assert exc.value.status_code == 503


def test_ttl_expired_cache_refetches(keys: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    inner = security._fetch_keys

    def counting() -> dict:
        calls.append(1)
        return inner()

    monkeypatch.setattr(security, "_fetch_keys", counting)
    security.verify_token(_token(keys))
    assert len(calls) == 1
    security._cache["at"] = time.monotonic() - 400
    security.verify_token(_token(keys))
    assert len(calls) == 2

"""Dual-vector EMA profiles (plan 4.5): beta=0.85, mean_version, atomic write via FOR UPDATE RPC."""

from __future__ import annotations

import json

import numpy as np
from postgrest.exceptions import APIError

BETA = 0.85
S_LIKE = 1.0
S_CLICK = 0.4
S_DISLIKE = 1.0
NEG_WEIGHT = 0.5
_STRENGTH = {"like": S_LIKE, "click": S_CLICK, "dislike": S_DISLIKE}
_MAX_RETRY = 5


def l2(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-10)


def ema_update(
    pos: np.ndarray | None, neg: np.ndarray | None, item_vec: np.ndarray, action: str
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """One event into the positive or negative vector; null side initializes to item direction."""
    if action not in _STRENGTH:
        raise ValueError(f"unknown action: {action}")
    s = _STRENGTH[action]
    base = neg if action == "dislike" else pos
    new = l2(item_vec if base is None else BETA * base + (1 - BETA) * s * item_vec)
    return (pos, new) if action == "dislike" else (new, neg)


def personalization(
    pos: np.ndarray | None, neg: np.ndarray | None, item_vecs: np.ndarray
) -> np.ndarray:
    """pers = I(pos)(pos.v) - 0.5*I(neg)max(0, neg.v); zero without a profile."""
    out = np.zeros(item_vecs.shape[0])
    if pos is not None:
        out = out + item_vecs @ pos
    if neg is not None:
        out = out - NEG_WEIGHT * np.maximum(0.0, item_vecs @ neg)
    return out


def _parse(raw: str | None) -> np.ndarray | None:
    return None if raw is None else np.asarray(json.loads(raw), dtype=np.float64)


def _dump(v: np.ndarray | None) -> str | None:
    return None if v is None else "[" + ",".join(f"{x:.9g}" for x in v) + "]"


def apply_event(
    client: object, user_id: str, item_vec: np.ndarray, action: str, mean_version: int = 1
) -> int:
    """Read-compute-write via FOR UPDATE compare-and-set RPC; retries on conflict."""
    for _ in range(_MAX_RETRY):
        result = (
            client.table("user_profiles")
            .select("pos_vec,neg_vec,n_events,mean_version,updated_at")
            .eq("user_id", user_id)
            .maybe_single()
            .execute()
        )
        row = result.data if result is not None else None
        if row is not None and row["mean_version"] != mean_version:
            raise ValueError(f"mean version mismatch for {user_id}")
        pos = _parse(row["pos_vec"]) if row else None
        neg = _parse(row["neg_vec"]) if row else None
        n = row["n_events"] if row else 0
        new_pos, new_neg = ema_update(pos, neg, item_vec, action)
        try:
            client.rpc(
                "update_profile_atomic",
                {
                    "p_user_id": user_id,
                    "p_pos": _dump(new_pos),
                    "p_neg": _dump(new_neg),
                    "p_n_events": n + 1,
                    "p_mean_version": mean_version,
                    "p_expected_updated_at": row["updated_at"] if row else None,
                },
            ).execute()
        except APIError as exc:
            if "conflict" in str(exc):
                continue
            raise
        return n + 1
    raise RuntimeError("profile update conflicts exceeded retries")

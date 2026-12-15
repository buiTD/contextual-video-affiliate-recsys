"""Unit tests for dual-vector EMA profiles (plan 4.5), written red-first."""

import numpy as np
import pytest
from postgrest.exceptions import APIError

from app.services.user_profile import (
    BETA,
    NEG_WEIGHT,
    S_CLICK,
    S_DISLIKE,
    S_LIKE,
    apply_event,
    ema_update,
    l2,
    personalization,
)

E0 = np.array([1.0, 0.0])
E1 = np.array([0.0, 1.0])


def test_ema_init_from_null_is_item_direction() -> None:
    pos, neg = ema_update(None, None, E1, "like")
    assert np.allclose(pos, E1)
    assert neg is None


def test_ema_like_strength() -> None:
    pos, _ = ema_update(E0, None, E1, "like")
    assert np.allclose(pos, l2(BETA * E0 + (1 - BETA) * S_LIKE * E1))


def test_ema_click_strength() -> None:
    pos, _ = ema_update(E0, None, E1, "click")
    assert np.allclose(pos, l2(BETA * E0 + (1 - BETA) * S_CLICK * E1))


def test_ema_dislike_updates_negative_only() -> None:
    pos, neg = ema_update(E0, E1, E0, "dislike")
    assert np.allclose(pos, E0)
    assert np.allclose(neg, l2(BETA * E1 + (1 - BETA) * S_DISLIKE * E0))


def test_ema_unknown_action_raises() -> None:
    with pytest.raises(ValueError):
        ema_update(None, None, E0, "share")


def test_ema_stays_unit_norm() -> None:
    rng = np.random.default_rng(3)
    pos = None
    for _ in range(5):
        pos, _ = ema_update(pos, None, rng.normal(size=2), "like")
    assert np.linalg.norm(pos) == pytest.approx(1.0)


def test_pers_positive_only() -> None:
    got = personalization(E0, None, np.array([E0, E1]))
    assert np.allclose(got, [1.0, 0.0])


def test_pers_negative_only_is_half_clipped() -> None:
    got = personalization(None, E0, np.array([E0, E1]))
    assert np.allclose(got, [-NEG_WEIGHT, 0.0])


def test_pers_both_vectors() -> None:
    got = personalization(E0, E1, np.array([E0, E1]))
    assert np.allclose(got, [1.0, -NEG_WEIGHT])


def test_pers_no_profile_is_zero() -> None:
    got = personalization(None, None, np.array([E0, E1]))
    assert np.allclose(got, [0.0, 0.0])


class _Result:
    def __init__(self, data: object) -> None:
        self.data = data


class _Query:
    def __init__(self, row: dict | None) -> None:
        self._row = row

    def select(self, *cols: str) -> "_Query":
        return self

    def eq(self, *args: object) -> "_Query":
        return self

    def maybe_single(self) -> "_Query":
        return self

    def execute(self) -> _Result | None:
        return None if self._row is None else _Result(self._row)


class _Rpc:
    def __init__(self, eff: object) -> None:
        self._eff = eff

    def execute(self) -> _Result:
        if isinstance(self._eff, Exception):
            raise self._eff
        return _Result(self._eff)


class FakeClient:
    def __init__(self, rows: list[dict | None], effects: list[object]) -> None:
        self.rows = list(rows)
        self.effects = list(effects)
        self.rpc_calls: list[dict] = []

    def table(self, name: str) -> _Query:
        assert name == "user_profiles"
        return _Query(self.rows.pop(0) if self.rows else None)

    def rpc(self, name: str, args: dict) -> _Rpc:
        assert name == "update_profile_atomic"
        self.rpc_calls.append(args)
        return _Rpc(self.effects.pop(0))


def _row(updated_at: str, n_events: int = 0, mean_version: int = 1) -> dict:
    return {
        "pos_vec": None,
        "neg_vec": None,
        "n_events": n_events,
        "mean_version": mean_version,
        "updated_at": updated_at,
    }


def test_apply_event_happy_path_passes_expected_timestamp() -> None:
    client = FakeClient([_row("t0")], [None])
    assert apply_event(client, "u1", E0, "like") == 1
    assert client.rpc_calls[0]["p_expected_updated_at"] == "t0"
    assert client.rpc_calls[0]["p_n_events"] == 1


def test_apply_event_missing_row_inserts_with_null_expected() -> None:
    client = FakeClient([None], [None])
    assert apply_event(client, "u1", E0, "like") == 1
    assert client.rpc_calls[0]["p_expected_updated_at"] is None


def test_apply_event_conflict_retries_with_fresh_read() -> None:
    client = FakeClient(
        [_row("t0"), _row("t1", n_events=1)],
        [APIError({"message": "profile conflict for user u1"}), None],
    )
    assert apply_event(client, "u1", E0, "like") == 2
    assert len(client.rpc_calls) == 2
    assert client.rpc_calls[1]["p_expected_updated_at"] == "t1"


def test_apply_event_mean_version_mismatch_raises() -> None:
    client = FakeClient([_row("t0", mean_version=2)], [])
    with pytest.raises(ValueError, match="mean version"):
        apply_event(client, "u1", E0, "like", mean_version=1)
    assert client.rpc_calls == []


def test_apply_event_exhausts_retries() -> None:
    client = FakeClient(
        [_row("t0")] * 5,
        [APIError({"message": "profile conflict"})] * 5,
    )
    with pytest.raises(RuntimeError):
        apply_event(client, "u1", E0, "like")

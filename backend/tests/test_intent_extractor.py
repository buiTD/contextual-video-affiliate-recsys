"""Unit tests for the batched extractor (batching, checkpoint resume, backoff)."""

import json
from pathlib import Path

import httpx
import pytest
from pipelines.extractors import intent_extractor as ie


class FakeResp:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeModels:
    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls = 0

    def generate_content(self, model: str, contents: str, config: object) -> FakeResp:
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResp(json.dumps(item))


class FakeClient:
    def __init__(self, responses: list) -> None:
        self.models = FakeModels(responses)


def _items(n: int) -> list[dict]:
    return [{"id": f"p{i}", "name": f"Product {i}"} for i in range(n)]


def _results(ids: list[str]) -> dict:
    return {
        "results": [
            {"id": i, "target_personas": ["x"], "usage_scenarios": ["y"], "solved_problems": ["z"]}
            for i in ids
        ]
    }


def test_batching_and_checkpoint_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = _items(25)
    fake = FakeClient(
        [_results([f"p{i}" for i in range(20)]), _results([f"p{i}" for i in range(20, 25)])]
    )
    monkeypatch.setattr(ie, "_client", lambda: fake)
    cp = tmp_path / "ck.jsonl"
    out = ie.extract_product_contexts(items, cp)
    assert len(out) == 25
    assert fake.models.calls == 2
    assert len(cp.read_text(encoding="utf-8").splitlines()) == 25
    fake2 = FakeClient([])
    monkeypatch.setattr(ie, "_client", lambda: fake2)
    out2 = ie.extract_product_contexts(items, cp)
    assert len(out2) == 25
    assert fake2.models.calls == 0


def test_backoff_retries_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Err503(Exception):
        code = 503

    fake = FakeClient([Err503(), _results(["p0"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    slept: list[int] = []
    monkeypatch.setattr(ie.time, "sleep", lambda s: slept.append(s))
    out = ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")
    assert len(out) == 1
    assert slept == [1]
    assert fake.models.calls == 2


def test_missing_id_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # batch p0,p1 returns only p0; retry of p1 returns nothing -> raise at batch=1
    fake = FakeClient([_results(["p0"]), _results([])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    with pytest.raises(ValueError):
        ie.extract_product_contexts(_items(2), tmp_path / "ck.jsonl")


def test_missing_id_retry_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([_results(["p0"]), _results(["p1"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    out = ie.extract_product_contexts(_items(2), tmp_path / "ck.jsonl")
    assert len(out) == 2
    assert fake.models.calls == 2


def test_malformed_checkpoint_line_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cp = tmp_path / "ck.jsonl"
    good = {"id": "p0", "target_personas": [], "usage_scenarios": [], "solved_problems": []}
    cp.write_text(json.dumps(good) + '\n{"id": "trunc', encoding="utf-8")
    fake = FakeClient([_results(["p1"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    out = ie.extract_product_contexts(_items(2), cp)
    assert len(out) == 2
    assert fake.models.calls == 1


def test_empty_response_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyResp:
        text = None

    class Models:
        def generate_content(self, **kwargs: object) -> EmptyResp:
            return EmptyResp()

    class Client:
        models = Models()

    monkeypatch.setattr(ie, "_client", lambda: Client())
    with pytest.raises(ValueError):
        ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")


def test_openai_compat_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://fake.local/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    calls: list[str] = []

    class Resp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"choices": [{"message": {"content": json.dumps(_results(["p0"]))}}]}

    def fake_post(url: str, **kwargs: object) -> Resp:
        calls.append(url)
        return Resp()

    monkeypatch.setattr(ie.httpx, "post", fake_post)
    out = ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")
    assert len(out) == 1
    assert calls and calls[0].endswith("/chat/completions")


def test_empty_results_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([{"results": []}])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    with pytest.raises(ValueError):
        ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")


def test_network_error_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([httpx.ConnectError("boom"), _results(["p0"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    slept: list[int] = []
    monkeypatch.setattr(ie.time, "sleep", lambda s: slept.append(s))
    out = ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")
    assert len(out) == 1
    assert slept == [1]
    assert fake.models.calls == 2


def test_hallucinated_id_raises_without_infinite_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeClient([_results(["bogus"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    with pytest.raises(ValueError, match="no requested ids"):
        ie.extract_product_contexts(_items(2), tmp_path / "ck.jsonl")
    assert fake.models.calls == 1


def test_truncated_checkpoint_is_repaired_before_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cp = tmp_path / "ck.jsonl"
    good = {"id": "p0", "target_personas": [], "usage_scenarios": [], "solved_problems": []}
    cp.write_text(json.dumps(good) + '\n{"id": "trunc', encoding="utf-8")
    fake = FakeClient([_results(["p1"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    out = ie.extract_product_contexts(_items(2), cp)
    assert [r["id"] for r in out] == ["p0", "p1"]
    reloaded, needs_rewrite = ie._load_done(cp)
    assert sorted(reloaded) == ["p0", "p1"]
    assert needs_rewrite is False


def test_programming_error_does_not_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeClient([KeyError("missing_key"), _results(["p0"])])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    slept: list[int] = []
    monkeypatch.setattr(ie.time, "sleep", lambda s: slept.append(s))
    with pytest.raises(KeyError):
        ie.extract_product_contexts(_items(1), tmp_path / "ck.jsonl")
    assert slept == []
    assert fake.models.calls == 1


def test_extract_script_intents_validates_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "results": [
            {
                "id": "s0",
                "dominant_mood": "focused",
                "latent_needs": ["quiet workspace"],
                "recommended_categories": [{"category": "tech", "weight": 0.9}],
                "bridge_copy": "Goi y tai nghe chong on.",
            }
        ]
    }
    fake = FakeClient([payload])
    monkeypatch.setattr(ie, "_client", lambda: fake)
    out = ie.extract_script_intents([{"id": "s0", "hook": "H"}], tmp_path / "s_ck.jsonl")
    assert len(out) == 1
    assert out[0]["recommended_categories"] == [{"category": "tech", "weight": 0.9}]


def test_http_payload_uses_strict_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    class Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            content = (
                '{"results":[{"id":"s0","dominant_mood":"focused","latent_needs":[],'
                '"recommended_categories":[],"bridge_copy":"x"}]}'
            )
            return {"choices": [{"message": {"content": content}}]}

    def fake_post(url: str, **kwargs: object) -> Resp:
        captured.update(kwargs["json"])
        return Resp()

    monkeypatch.setattr(ie.httpx, "post", fake_post)
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "k")
    ie._call_http("prompt", ie.ScriptBatch)
    fmt = captured["response_format"]["json_schema"]
    assert fmt["strict"] is True

    def objects(node: object):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for value in node.values():
                yield from objects(value)
        elif isinstance(node, list):
            for value in node:
                yield from objects(value)

    assert all(o.get("additionalProperties") is False for o in objects(fmt["schema"]))

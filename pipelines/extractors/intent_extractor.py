"""Batched Gemini latent-intent extraction with JSONL checkpoint and backoff.

Model is configurable via GEMINI_MODEL (gemini-2.5-flash is retired for new
keys; default gemini-3.8-flash). thinking_budget=0 keeps latency/cost down.
Retries 429/503 with exponential backoff; checkpoint lets a run resume.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from pipelines.extractors.llm_schemas import ProductBatch, ScriptBatch
from pipelines.net import SSL_CTX

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
BATCH = 20
MAX_RETRY = 5
RETRY_CODES = {429, 503, 504}


def _client() -> genai.Client:
    return genai.Client(http_options=types.HttpOptions(timeout=60000))


def _retry_delay(exc: Exception, attempt: int) -> int | None:
    """Return backoff seconds for transient HTTP/network failures, else None."""
    code = (
        exc.response.status_code
        if isinstance(exc, httpx.HTTPStatusError)
        else getattr(exc, "code", None)
    )
    if code in RETRY_CODES:
        return 30 if code == 429 else 2**attempt
    if isinstance(exc, (httpx.TransportError, TimeoutError, OSError)):
        return 2**attempt
    return None


def _retry(fn: Callable[[], object]):
    """Retry only transient HTTP (429/503/504) and network transport errors."""
    for attempt in range(MAX_RETRY):
        try:
            return fn()
        except Exception as exc:
            delay = _retry_delay(exc, attempt)
            if delay is not None and attempt < MAX_RETRY - 1:
                time.sleep(delay)
                continue
            raise


def _call(client: genai.Client, prompt: str, schema: type[BaseModel]):
    cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        response_mime_type="application/json",
        response_schema=schema,
    )
    return _retry(
        lambda: client.models.generate_content(model=MODEL, contents=prompt, config=cfg),
    )


def _strict_schema(schema: type[BaseModel]) -> dict:
    """Strict mode (OpenAI-compatible) requires additionalProperties:false on every object."""
    raw = schema.model_json_schema()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node["additionalProperties"] = False
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(raw)
    return raw


def _call_http(prompt: str, schema: type[BaseModel]):
    """OpenAI-compatible path (Groq/OpenRouter/etc.); json_schema + pydantic validation."""
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    payload = {
        "model": os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"),
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "batch", "schema": _strict_schema(schema), "strict": True},
        },
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"}

    def once():
        resp = httpx.post(
            base + "/chat/completions",
            json=payload,
            headers=headers,
            timeout=60,
            trust_env=False,  # env NO_PROXY "[::1]" breaks httpx URL parsing
            verify=SSL_CTX,
        )
        resp.raise_for_status()
        return SimpleNamespace(text=resp.json()["choices"][0]["message"]["content"])

    return _retry(once)


def _load_done(checkpoint: Path) -> tuple[dict[str, dict], bool]:
    """Load valid checkpoint lines; return (records_by_id, needs_rewrite)."""
    done: dict[str, dict] = {}
    if not checkpoint.exists():
        return done, False
    raw = checkpoint.read_bytes()
    needs_rewrite = bool(raw) and not raw.endswith(b"\n")
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            needs_rewrite = True
            continue  # truncated tail from a killed run; rewrite clean lines before appending
        if isinstance(rec, dict) and isinstance(rec.get("id"), str):
            done[rec["id"]] = rec
        else:
            needs_rewrite = True
    return done, needs_rewrite


def _fetch_results(
    batch: list[dict],
    schema: type[BaseModel],
    prompt_builder: Callable[[list[dict]], str],
    use_http: bool,
    client: genai.Client | None,
) -> list:
    """Fetch one batch; drop hallucinated ids and re-request only omitted requested ids."""
    prompt = prompt_builder(batch)
    resp = _call_http(prompt, schema) if use_http else _call(client, prompt, schema)
    if not resp.text:
        raise ValueError("empty model response")
    parsed = schema.model_validate_json(resp.text)
    if not parsed.results:
        raise ValueError("model returned empty results")
    wanted = {it["id"] for it in batch}
    kept = [rec for rec in parsed.results if rec.id in wanted]
    if not kept:
        raise ValueError(f"model returned no requested ids: {sorted(wanted)}")
    missing = wanted - {rec.id for rec in kept}
    if missing:
        sub = [it for it in batch if it["id"] in missing]
        return kept + _fetch_results(sub, schema, prompt_builder, use_http, client)
    return kept


def _enrich(
    items: list[dict],
    schema: type[BaseModel],
    prompt_builder: Callable[[list[dict]], str],
    checkpoint: Path,
) -> list[dict]:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    done, needs_rewrite = _load_done(checkpoint)
    if needs_rewrite:
        clean = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values())
        checkpoint.write_text(clean, encoding="utf-8")
    pending = [it for it in items if it["id"] not in done]
    use_http = bool(os.environ.get("LLM_BASE_URL"))
    client = None if use_http else _client()
    with checkpoint.open("a", encoding="utf-8") as fh:
        for i in range(0, len(pending), BATCH):
            batch = pending[i : i + BATCH]
            for rec in _fetch_results(batch, schema, prompt_builder, use_http, client):
                row = rec.model_dump()
                done[row["id"]] = row
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    return [done[it["id"]] for it in items if it["id"] in done]


def _script_prompt(batch: list[dict]) -> str:
    return (
        "For each short-video script, infer dominant_mood, latent_needs (hidden customer "
        "needs), recommended_categories (category + weight 0..1), bridge_copy (one Vietnamese "
        "sentence linking script to product). recommended_categories.category MUST be one of: "
        "book, tech, cosmetics, health, perfume, fashion. Return JSON {results:[{id,...}]}."
        "\nScripts: " + json.dumps(batch, ensure_ascii=False)
    )


def _product_prompt(batch: list[dict]) -> str:
    return (
        "For each product, infer target_personas, usage_scenarios, solved_problems. "
        "Return JSON {results:[{id,...}]}.\nProducts: " + json.dumps(batch, ensure_ascii=False)
    )


def extract_script_intents(scripts: list[dict], checkpoint: Path) -> list[dict]:
    """Enrich scripts with latent intent; resumes from checkpoint."""
    return _enrich(scripts, ScriptBatch, _script_prompt, checkpoint)


def extract_product_contexts(products: list[dict], checkpoint: Path) -> list[dict]:
    """Enrich products with usage context; resumes from checkpoint."""
    return _enrich(products, ProductBatch, _product_prompt, checkpoint)

"""Shared pytest fixtures: isolate unit tests from host env vars (.env)."""

import pytest


@pytest.fixture(autouse=True)
def _clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("JINA_API_KEY", "LLM_BASE_URL", "EMBED_MODEL"):
        monkeypatch.delenv(var, raising=False)

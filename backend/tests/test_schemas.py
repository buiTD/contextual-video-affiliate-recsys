"""Unit tests for the Pydantic v2 API schemas (validation boundaries)."""

import pytest
from pydantic import ValidationError

from app.schemas.feed_schema import FeedResponse, ProductCard
from app.schemas.sandbox_schema import SandboxRequest


def test_product_card_rejects_nonpositive_price() -> None:
    with pytest.raises(ValidationError):
        ProductCard(id="a", name="A", category="book", price=0)


def test_sandbox_request_length_bounds() -> None:
    with pytest.raises(ValidationError):
        SandboxRequest(text="")
    with pytest.raises(ValidationError):
        SandboxRequest(text="x" * 2001)
    assert SandboxRequest(text="x" * 2000).text


def test_feed_response_roundtrip() -> None:
    resp = FeedResponse(
        request_id="r",
        script_id="s",
        items=[ProductCard(id="a", name="A", category="book", price=5)],
    )
    assert resp.items[0].id == "a"
    assert FeedResponse.model_validate_json(resp.model_dump_json()).script_id == "s"

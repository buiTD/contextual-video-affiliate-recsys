"""Feed request/response schemas (Pydantic v2)."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class FeedRequest(BaseModel):
    script_id: str = Field(min_length=1, max_length=64)


class FeedbackRequest(BaseModel):
    request_id: UUID
    item_id: str = Field(min_length=1, max_length=64)
    action: Literal["like", "click", "dislike"]


class ProductCard(BaseModel):
    id: str
    name: str
    category: str
    price: float = Field(gt=0)
    score: float = 0.0
    bridge_copy: str = ""


class FeedResponse(BaseModel):
    request_id: str
    script_id: str
    items: list[ProductCard]

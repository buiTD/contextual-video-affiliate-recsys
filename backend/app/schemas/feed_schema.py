"""Feed response schemas (Pydantic v2)."""

from pydantic import BaseModel, Field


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

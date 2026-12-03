"""Load and validate the raw product catalog.

Normalizes Unicode to NFC, drops invalid rows (non-positive price, unknown
category) and de-duplicates by product name.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

Category = Literal["book", "tech", "cosmetics", "health", "perfume", "fashion"]


class RawProduct(BaseModel):
    """A single raw catalog row before LLM enrichment."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: Category
    price: float = Field(gt=0)
    description: str = ""

    @field_validator("id", "name", "description", mode="before")
    @classmethod
    def _normalize_nfc(cls, value: object) -> object:
        """Normalize Vietnamese text to NFC so hashing/dedupe are stable."""
        if not isinstance(value, str):
            return value  # non-str must fail pydantic validation, not crash NFC
        return unicodedata.normalize("NFC", value).strip()


def load_and_validate_products(raw_path: Path) -> list[RawProduct]:
    """Read raw JSON and return clean, de-duplicated products.

    Args:
        raw_path: Path to a JSON array of raw product objects.

    Returns:
        Valid products, NFC-normalized, unique by id and case-folded name.
    """
    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("expected a JSON array of products")
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    products: list[RawProduct] = []
    for row in rows:
        try:
            product = RawProduct.model_validate(row)
        except ValidationError:
            continue
        key = product.name.casefold()
        if product.id in seen_ids or key in seen_names:
            continue
        seen_ids.add(product.id)
        seen_names.add(key)
        products.append(product)
    return products

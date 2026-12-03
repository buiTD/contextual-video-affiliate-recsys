"""Fetch a small public Amazon-Reviews-2023 metadata subset (500 products).

Streams only the prefix of each category metadata file (early stop), filters
rows with a positive price, and maps Amazon categories onto the project's six
categories. Provenance: McAuley-Lab/Amazon-Reviews-2023 (Hugging Face).
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from pipelines.net import SSL_CTX

BASE = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/"
)
# (project category, source file, optional title keywords to isolate a niche)
SOURCES: list[tuple[str, str, tuple[str, ...] | None]] = [
    ("book", "meta_Books.jsonl", None),
    ("tech", "meta_Electronics.jsonl", None),
    ("cosmetics", "meta_Beauty_and_Personal_Care.jsonl", None),
    ("health", "meta_Health_and_Household.jsonl", None),
    ("perfume", "meta_All_Beauty.jsonl", ("perfume", "fragrance", "eau de", "cologne", "parfum")),
    ("fashion", "meta_Amazon_Fashion.jsonl", None),
]
PER_CATEGORY = 84
TOTAL = 500


def _stream(url: str):
    """Yield lines from a remote file via httpx streaming, closing cleanly on early stop."""
    with httpx.stream(
        "GET",
        url,
        follow_redirects=True,
        timeout=120,
        trust_env=False,
        verify=SSL_CTX,
    ) as resp:
        resp.raise_for_status()
        yield from resp.iter_lines()


def collect(
    category: str,
    filename: str,
    keywords: tuple[str, ...] | None,
    seen_ids: set[str] | None = None,
    seen_names: set[str] | None = None,
) -> list[dict]:
    out: list[dict] = []
    if seen_ids is None:
        seen_ids = set()
    if seen_names is None:
        seen_names = set()
    for line in _stream(BASE + filename):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        asin = (rec.get("parent_asin") or rec.get("asin") or "").strip()
        title = (rec.get("title") or "").strip()
        price = rec.get("price")
        if not asin or not title or isinstance(price, bool):
            continue
        if not isinstance(price, (int, float)) or price <= 0:
            continue
        if keywords and not any(k in title.lower() for k in keywords):
            continue
        key = title.casefold()
        if asin in seen_ids or key in seen_names:
            continue
        seen_ids.add(asin)
        seen_names.add(key)
        desc = rec.get("description") or []
        if isinstance(desc, list):
            desc = " ".join(desc)
        out.append(
            {
                "id": asin,
                "name": title,
                "category": category,
                "price": float(price),
                "description": str(desc)[:500],
            }
        )
        if len(out) >= PER_CATEGORY:
            break
    return out


def main() -> None:
    products: list[dict] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for category, filename, keywords in SOURCES:
        rows = collect(category, filename, keywords, seen_ids=seen_ids, seen_names=seen_names)
        if not rows:
            raise RuntimeError(f"no rows fetched for {category}")
        print(f"{category}: {len(rows)}")
        products.extend(rows)
    products = products[:TOTAL]
    dest = Path(__file__).resolve().parents[2] / "data" / "raw" / "products_raw.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(products, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(products)} products -> {dest}")


if __name__ == "__main__":
    main()

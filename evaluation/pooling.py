"""TREC blind pooling, Quadratic Weighted Kappa, and dev golden JSON tooling (N17)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.services.catalog_index import CatalogIndex

ARM_NAMES = ("raw_global", "ctx_global", "soft_hybrid", "soft_hybrid_mmr")
DEFAULT_DEPTH = 10
DEFAULT_SEED = 42
VALID_REL = frozenset({0, 1, 2})
CANDIDATE_JSON_FIELDS = (
    "product_id",
    "name",
    "category",
    "price",
    "description",
    "rel",
)


def build_blind_pool(
    rankings: Mapping[str, Sequence[str]],
    depth: int = DEFAULT_DEPTH,
    seed: int = DEFAULT_SEED,
) -> tuple[list[str], dict[str, list[str]]]:
    """Merge top-``depth`` rankings, deduplicate, and shuffle deterministically.

    Returns:
        Tuple of ``(shuffled_pool_ids, provenance)`` where ``provenance`` maps
        each pooled product ID to the sorted list of arm names that retrieved it.
    """
    if depth <= 0:
        raise ValueError("depth must be positive")
    prov_sets: dict[str, set[str]] = {}
    for arm in sorted(rankings):
        for item_id in rankings[arm][:depth]:
            prov_sets.setdefault(item_id, set()).add(arm)
    if not prov_sets:
        return [], {}
    pool_ids = sorted(prov_sets)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool_ids))
    shuffled = [pool_ids[int(i)] for i in order]
    provenance = {item_id: sorted(arms) for item_id, arms in sorted(prov_sets.items())}
    return shuffled, provenance


def _validate_ratings(values: Sequence[int], n_classes: int, name: str) -> np.ndarray:
    arr = np.empty(len(values), dtype=np.int64)
    for i, val in enumerate(values):
        if type(val) is not int or not (0 <= val < n_classes):
            raise ValueError(f"{name}[{i}] must be int in [0, {n_classes - 1}], got {val!r}")
        arr[i] = val
    return arr


def quadratic_weighted_kappa(
    y_a: Sequence[int],
    y_b: Sequence[int],
    n_classes: int = 3,
) -> float:
    """Compute Quadratic Weighted Cohen's kappa over ordinal integer labels."""
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    if len(y_a) == 0 or len(y_a) != len(y_b):
        raise ValueError("rating sequences must be non-empty and equal length")
    a = _validate_ratings(y_a, n_classes, "y_a")
    b = _validate_ratings(y_b, n_classes, "y_b")
    observed = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(observed, (a, b), 1.0)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(a)
    idx = np.arange(n_classes, dtype=np.float64)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / ((n_classes - 1) ** 2)
    denom = float((weights * expected).sum())
    if denom == 0.0:
        # Both raters assigned the exact same single class to every item.
        return 1.0
    return 1.0 - float((weights * observed).sum()) / denom


def validate_golden_labels(
    labels: Mapping[str, Mapping[str, int]],
    dev_script_ids: set[str],
    catalog_ids: set[str],
) -> None:
    """Verify dev-only coverage, catalog membership, and relevance values."""
    extra = sorted(set(labels) - dev_script_ids)
    if extra:
        raise ValueError(f"non-dev script leakage detected: {extra}")
    missing = sorted(dev_script_ids - set(labels))
    if missing:
        raise ValueError(f"missing dev scripts: {missing}")
    for script_id, items in labels.items():
        if not items:
            raise ValueError(f"script {script_id!r} has no labeled items")
        for product_id, rel in items.items():
            if product_id not in catalog_ids:
                raise ValueError(f"unknown product id {product_id!r} for script {script_id!r}")
            if type(rel) is not int or rel not in VALID_REL:
                raise ValueError(
                    f"invalid rel {rel!r} for ({script_id!r}, {product_id!r}); expected 0, 1, or 2"
                )


def write_labeling_json(payload: Mapping[str, object], path: Path) -> None:
    """Write a grouped blind labeling JSON sheet, rejecting extra/missing candidate keys."""
    scripts = payload.get("scripts")
    if not isinstance(scripts, list):
        raise ValueError("payload['scripts'] must be a list")
    expected_keys = set(CANDIDATE_JSON_FIELDS)
    for entry in scripts:
        candidates = entry.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError(f"script {entry.get('script_id')!r} candidates must be a list")
        for cand in candidates:
            keys = set(cand.keys())
            if keys != expected_keys:
                raise ValueError(
                    f"invalid candidate keys for {entry.get('script_id')!r}: "
                    f"{sorted(keys)} != {sorted(expected_keys)}"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_golden_json(
    path: Path,
    dev_script_ids: set[str],
    catalog_ids: set[str],
) -> dict[str, dict[str, int]]:
    """Load a completed grouped blind labeling JSON and validate completeness and schema."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("scripts"), list):
        raise ValueError("golden pool JSON must be an object with a 'scripts' list")
    labels: dict[str, dict[str, int]] = {}
    for entry in data["scripts"]:
        script_id = str(entry["script_id"]).strip()
        if script_id in labels:
            raise ValueError(f"duplicate script_id {script_id!r}")
        script_labels: dict[str, int] = {}
        for cand in entry["candidates"]:
            product_id = str(cand["product_id"]).strip()
            if product_id in script_labels:
                raise ValueError(f"duplicate product_id {product_id!r} for script {script_id!r}")
            rel = cand.get("rel")
            if type(rel) is not int or rel not in VALID_REL:
                raise ValueError(
                    f"invalid rel {rel!r} for ({script_id!r}, {product_id!r}); expected 0, 1, or 2"
                )
            script_labels[product_id] = rel
        labels[script_id] = script_labels
    validate_golden_labels(labels, dev_script_ids, catalog_ids)
    return labels


def _ensure_backend_on_path(root: Path) -> None:
    backend_dir = str(root / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)


def rank_script_arms(
    index: CatalogIndex,
    query_emb: np.ndarray,
    category: str,
    depth: int = DEFAULT_DEPTH,
) -> dict[str, list[str]]:
    """Produce top-``depth`` rankings for the 4 fixed pooling arms (epsilon=0)."""
    if depth <= 0:
        raise ValueError("depth must be positive")
    from app.services.reranker import compute_hybrid_scores, mmr_diversify
    from app.services.retrieval import soft_candidates

    sims_raw = index.emb_raw @ query_emb
    raw_global = [index.ids[int(i)] for i in np.argsort(-sims_raw, kind="stable")[:depth]]

    sims_ctx = index.emb_ctx @ query_emb
    ctx_global = [index.ids[int(i)] for i in np.argsort(-sims_ctx, kind="stable")[:depth]]

    cand = soft_candidates(index, query_emb, category)
    # Golden scripts have NULL latent intent (limitation 11); use exact category match only.
    cat_affinity = np.asarray(
        [1.0 if index.categories[i] == category else 0.0 for i in cand],
        dtype=np.float64,
    )
    zeros = np.zeros(len(cand), dtype=np.float64)
    scores = compute_hybrid_scores(
        index.emb_ctx[cand] @ query_emb,
        None,
        0,
        cat_affinity,
        zeros,
        zeros,
    )
    soft_hybrid = [index.ids[cand[int(j)]] for j in np.argsort(-scores, kind="stable")[:depth]]
    mmr_order, _ = mmr_diversify(
        scores,
        index.emb_centered[cand],
        k=depth,
        lam=0.7,
        epsilon=0.0,
    )
    soft_hybrid_mmr = [index.ids[cand[int(j)]] for j in mmr_order]
    return {
        "raw_global": raw_global,
        "ctx_global": ctx_global,
        "soft_hybrid": soft_hybrid,
        "soft_hybrid_mmr": soft_hybrid_mmr,
    }


def generate_dev_pool(
    root: Path | None = None,
    depth: int = DEFAULT_DEPTH,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Generate the blind TREC labeling JSON and separate provenance map for dev only."""
    root = root or Path(__file__).resolve().parents[1]
    _ensure_backend_on_path(root)
    from pipelines.crawlers.product_loader import load_and_validate_products
    from pipelines.crawlers.script_loader import load_curated_scripts

    from app.services.catalog_index import CatalogIndex

    products = load_and_validate_products(root / "data" / "raw" / "products_raw.json")
    scripts = load_curated_scripts(root / "data" / "raw" / "scripts_raw.json")
    proc = root / "data" / "processed"
    emb_raw = np.load(proc / "product_emb_raw.npy").astype(np.float32)
    emb_ctx = np.load(proc / "product_emb_ctx.npy").astype(np.float32)
    emb_centered = np.load(proc / "product_emb_centered.npy").astype(np.float32)
    script_emb = np.load(proc / "script_emb.npy").astype(np.float32)

    if emb_raw.shape[0] != len(products):
        raise ValueError("emb_raw row mismatch")
    if emb_ctx.shape[0] != len(products):
        raise ValueError("emb_ctx row mismatch")
    if emb_centered.shape[0] != len(products):
        raise ValueError("emb_centered row mismatch")
    if script_emb.shape[0] != len(scripts):
        raise ValueError("script_emb row mismatch")

    prod_by_id = {p.id: p for p in products}
    index = CatalogIndex(
        ids=[p.id for p in products],
        names=[p.name for p in products],
        categories=[p.category for p in products],
        prices=[float(p.price) for p in products],
        emb_raw=emb_raw,
        emb_ctx=emb_ctx,
        emb_centered=emb_centered,
    )
    dev_scripts = [(idx, s) for idx, s in enumerate(scripts) if s.split == "dev"]
    if not dev_scripts:
        raise ValueError("no dev scripts found")

    script_entries: list[dict[str, object]] = []
    provenance: dict[str, dict[str, list[str]]] = {}
    sizes: list[int] = []
    for k, (script_idx, script) in enumerate(dev_scripts):
        rankings = rank_script_arms(index, script_emb[script_idx], script.category, depth=depth)
        pool_ids, prov = build_blind_pool(rankings, depth=depth, seed=seed + k)
        provenance[script.id] = prov
        sizes.append(len(pool_ids))
        script_entries.append(
            {
                "script_id": script.id,
                "category": script.category,
                "hook": script.hook,
                "scenes": list(script.scenes),
                "voiceover": script.voiceover,
                "candidates": [
                    {
                        "product_id": prod.id,
                        "name": prod.name,
                        "category": prod.category,
                        "price": float(prod.price),
                        "description": prod.description,
                        "rel": None,
                    }
                    for pid in pool_ids
                    for prod in (prod_by_id[pid],)
                ],
            }
        )

    eval_dir = root / "data" / "evaluation"
    blind_payload: dict[str, object] = {
        "split": "dev",
        "rubric": "docs/labeling_rubric.md",
        "instructions": (
            "Thay null bằng 0 (không liên quan), 1 (liên quan một phần), "
            "hoặc 2 (đúng nhu cầu/ngữ cảnh)."
        ),
        "scripts": script_entries,
    }
    write_labeling_json(blind_payload, eval_dir / "blind_pool_dev.json")
    summary: dict[str, object] = {
        "split": "dev",
        "depth": depth,
        "seed": seed,
        "arms": list(ARM_NAMES),
        "n_scripts": len(dev_scripts),
        "total_pairs": sum(sizes),
        "pool_sizes": {
            "min": int(min(sizes)),
            "median": float(np.median(sizes)),
            "max": int(max(sizes)),
        },
        "provenance": provenance,
    }
    (eval_dir / "blind_pool_dev_provenance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def convert_dev_pool_to_golden(root: Path | None = None) -> Path:
    """Validate the completed dev labeling JSON and export ``golden_dev.json``."""
    root = root or Path(__file__).resolve().parents[1]
    from pipelines.crawlers.product_loader import load_and_validate_products
    from pipelines.crawlers.script_loader import load_curated_scripts

    products = load_and_validate_products(root / "data" / "raw" / "products_raw.json")
    scripts = load_curated_scripts(root / "data" / "raw" / "scripts_raw.json")
    dev_script_ids = {s.id for s in scripts if s.split == "dev"}
    catalog_ids = {p.id for p in products}
    eval_dir = root / "data" / "evaluation"
    labels = load_golden_json(eval_dir / "blind_pool_dev.json", dev_script_ids, catalog_ids)
    out_path = eval_dir / "golden_dev.json"
    payload = {
        "split": "dev",
        "n_scripts": len(labels),
        "rubric": "docs/labeling_rubric.md",
        "labels": labels,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="TREC blind pooling tooling for dev golden set.")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Generate blind_pool_dev.json and provenance JSON.")
    gen.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sub.add_parser("convert", help="Validate blind_pool_dev.json and write golden_dev.json.")
    args = parser.parse_args()
    if args.command == "generate":
        summary = generate_dev_pool(depth=args.depth, seed=args.seed)
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k != "provenance"},
                ensure_ascii=False,
            )
        )
    elif args.command == "convert":
        out = convert_dev_pool_to_golden()
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

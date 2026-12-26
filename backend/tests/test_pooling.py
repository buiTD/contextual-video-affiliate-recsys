"""Tests for TREC blind pooling, QWK, JSON export/import, and golden validation (red-first)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from evaluation.pooling import (
    ARM_NAMES,
    CANDIDATE_JSON_FIELDS,
    build_blind_pool,
    convert_dev_pool_to_golden,
    load_golden_json,
    quadratic_weighted_kappa,
    rank_script_arms,
    validate_golden_labels,
    write_labeling_json,
)

from app.services.catalog_index import CatalogIndex


def test_build_blind_pool_union_dedup_depth_and_provenance() -> None:
    rankings = {
        "b_arm": ["p2", "p3", "p4"],
        "a_arm": ["p1", "p2", "p5"],
    }
    pool, prov = build_blind_pool(rankings, depth=2, seed=7)
    assert set(pool) == {"p1", "p2", "p3"}
    assert len(pool) == 3
    assert prov == {
        "p1": ["a_arm"],
        "p2": ["a_arm", "b_arm"],
        "p3": ["b_arm"],
    }
    assert "p4" not in prov
    assert "p5" not in prov


def test_build_blind_pool_deterministic_and_blinded_shuffle() -> None:
    ids = [f"p{i:02d}" for i in range(12)]
    rankings = {"a_arm": ids[:6], "b_arm": ids[6:]}
    pool1, _ = build_blind_pool(rankings, depth=10, seed=42)
    pool2, _ = build_blind_pool(rankings, depth=10, seed=42)
    pool3, _ = build_blind_pool(rankings, depth=10, seed=99)
    assert pool1 == pool2
    assert pool1 != pool3
    assert pool1 != ids


def test_build_blind_pool_empty_short_and_bad_depth() -> None:
    assert build_blind_pool({}, depth=10, seed=1) == ([], {})
    pool, prov = build_blind_pool({"a": ["x"]}, depth=10, seed=1)
    assert pool == ["x"]
    assert prov == {"x": ["a"]}
    with pytest.raises(ValueError, match="depth"):
        build_blind_pool({"a": ["x"]}, depth=0, seed=1)


def test_qwk_perfect_and_opposite() -> None:
    y = [0, 1, 2, 1, 0]
    assert quadratic_weighted_kappa(y, y) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([0, 0, 2, 2], [2, 2, 0, 0]) == pytest.approx(-1.0)


def test_qwk_partial_disagreement_matches_exact_formula() -> None:
    a = [0, 1, 2, 1, 0]
    b = [0, 2, 2, 1, 1]
    n = len(a)
    o = np.zeros((3, 3), dtype=np.float64)
    for ia, ib in zip(a, b, strict=True):
        o[ia, ib] += 1.0
    e = np.outer(o.sum(axis=1), o.sum(axis=0)) / n
    idx = np.arange(3, dtype=np.float64)
    w = ((idx[:, None] - idx[None, :]) ** 2) / 4.0
    expected = 1.0 - float((w * o).sum()) / float((w * e).sum())
    assert quadratic_weighted_kappa(a, b) == pytest.approx(expected)


def test_qwk_constant_edge_cases() -> None:
    assert quadratic_weighted_kappa([1, 1, 1], [1, 1, 1]) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([0, 0], [2, 2]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("a", "b", "n_classes"),
    [
        ([], [], 3),
        ([0, 1], [0], 3),
        ([0, -1], [0, 1], 3),
        ([0, 3], [0, 1], 3),
        ([True, 0], [1, 0], 3),
        ([0, 1], [0, 1], 1),
    ],
)
def test_qwk_invalid_inputs_raise(a: list[int], b: list[int], n_classes: int) -> None:
    with pytest.raises(ValueError):
        quadratic_weighted_kappa(a, b, n_classes=n_classes)


def test_validate_golden_labels_valid_and_errors() -> None:
    dev_ids = {"d1", "d2"}
    cat_ids = {"p1", "p2"}
    valid = {"d1": {"p1": 2, "p2": 0}, "d2": {"p1": 1}}
    validate_golden_labels(valid, dev_ids, cat_ids)

    # Leakage from feed/test
    with pytest.raises(ValueError, match="non-dev|leak"):
        validate_golden_labels({**valid, "test-01": {"p1": 1}}, dev_ids, cat_ids)

    # Missing dev script
    with pytest.raises(ValueError, match="missing"):
        validate_golden_labels({"d1": {"p1": 1}}, dev_ids, cat_ids)

    # Unknown product
    with pytest.raises(ValueError, match="unknown product"):
        validate_golden_labels({"d1": {"bad": 1}, "d2": {"p1": 1}}, dev_ids, cat_ids)

    # Invalid relevance values (including bool)
    for bad in (-1, 3, True):
        with pytest.raises(ValueError, match="rel"):
            validate_golden_labels({"d1": {"p1": bad}, "d2": {"p1": 1}}, dev_ids, cat_ids)


def test_write_and_load_golden_json(tmp_path: Path) -> None:
    json_path = tmp_path / "blind_pool_dev.json"
    payload = {
        "split": "dev",
        "rubric": "docs/labeling_rubric.md",
        "scripts": [
            {
                "script_id": "d1",
                "category": "book",
                "hook": "Mẹo đọc sách hiệu quả cho người mới",
                "scenes": ["Cảnh 1", "Cảnh 2"],
                "voiceover": "Đọc ít mà nhớ lâu.",
                "candidates": [
                    {
                        "product_id": "p1",
                        "name": "How to Read",
                        "category": "book",
                        "price": 12.5,
                        "description": "Practical guide",
                        "rel": None,
                    },
                    {
                        "product_id": "p2",
                        "name": "Coffee Mug",
                        "category": "home",
                        "price": 8.0,
                        "description": "Ceramic mug",
                        "rel": None,
                    },
                ],
            }
        ],
    }
    write_labeling_json(payload, json_path)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    script = loaded["scripts"][0]
    assert script["hook"] == "Mẹo đọc sách hiệu quả cho người mới"
    for cand in script["candidates"]:
        assert set(cand.keys()) == set(CANDIDATE_JSON_FIELDS)
        assert cand["rel"] is None
        for forbidden in ("arm", "arms", "score", "rank", "provenance"):
            assert forbidden not in cand

    # Extra hidden key must be rejected
    bad_payload = json.loads(json.dumps(payload))
    bad_payload["scripts"][0]["candidates"][0]["arm"] = "raw_global"
    with pytest.raises(ValueError):
        write_labeling_json(bad_payload, tmp_path / "bad.json")

    # Null rel fails strict load
    with pytest.raises(ValueError, match="rel"):
        load_golden_json(json_path, {"d1"}, {"p1", "p2"})

    # Fill valid labels -> loads cleanly
    filled = tmp_path / "filled.json"
    filled_payload = json.loads(json.dumps(payload))
    filled_payload["scripts"][0]["candidates"][0]["rel"] = 2
    filled_payload["scripts"][0]["candidates"][1]["rel"] = 0
    write_labeling_json(filled_payload, filled)
    assert load_golden_json(filled, {"d1"}, {"p1", "p2"}) == {"d1": {"p1": 2, "p2": 0}}

    # Invalid rel types/values raise
    for bad_rel in ("2", 3, True):
        bad_rel_path = tmp_path / "bad_rel.json"
        p = json.loads(json.dumps(filled_payload))
        p["scripts"][0]["candidates"][0]["rel"] = bad_rel
        write_labeling_json(p, bad_rel_path)
        with pytest.raises(ValueError, match="rel"):
            load_golden_json(bad_rel_path, {"d1"}, {"p1", "p2"})

    # Duplicate script_id raises
    dup_script_path = tmp_path / "dup_script.json"
    dup_script = json.loads(json.dumps(filled_payload))
    dup_script["scripts"].append(json.loads(json.dumps(filled_payload["scripts"][0])))
    write_labeling_json(dup_script, dup_script_path)
    with pytest.raises(ValueError, match="duplicate script"):
        load_golden_json(dup_script_path, {"d1"}, {"p1", "p2"})

    # Duplicate product_id within a script raises
    dup_prod_path = tmp_path / "dup_prod.json"
    dup_prod = json.loads(json.dumps(filled_payload))
    dup_prod["scripts"][0]["candidates"].append(
        json.loads(json.dumps(filled_payload["scripts"][0]["candidates"][0]))
    )
    write_labeling_json(dup_prod, dup_prod_path)
    with pytest.raises(ValueError, match="duplicate product"):
        load_golden_json(dup_prod_path, {"d1"}, {"p1", "p2"})


def test_rank_script_arms_distinct_embeddings_and_mmr_diversity() -> None:
    emb_raw = np.array(
        [
            [1.0, 0.0, 0.0],  # p0: best in raw
            [0.9, 0.1, 0.0],  # p1
            [0.1, 0.9, 0.0],  # p2
            [0.0, 0.0, 1.0],  # p3
        ],
        dtype=np.float32,
    )
    emb_ctx = np.array(
        [
            [0.0, 1.0, 0.0],  # p0 (book)
            [0.99, 0.1, 0.0],  # p1 (book): best in ctx
            [0.98, 0.1, 0.0],  # p2 (book): near-twin of p1 in ctx
            [0.85, 0.0, 0.5],  # p3 (home): distinct vector
        ],
        dtype=np.float32,
    )
    # p1 and p2 are identical in centered space; p3 is orthogonal to them.
    emb_centered = np.array(
        [
            [0.0, 1.0, 0.0],  # p0
            [1.0, 0.0, 0.0],  # p1
            [1.0, 0.0, 0.0],  # p2 (twin of p1)
            [0.0, 0.0, 1.0],  # p3 (orthogonal)
        ],
        dtype=np.float32,
    )
    index = CatalogIndex(
        ids=["p0", "p1", "p2", "p3"],
        names=["P0", "P1", "P2", "P3"],
        categories=["book", "book", "book", "home"],
        prices=[10.0, 12.0, 12.0, 15.0],
        emb_raw=emb_raw,
        emb_ctx=emb_ctx,
        emb_centered=emb_centered,
    )
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    arms1 = rank_script_arms(index, query, category="book", depth=3)
    arms2 = rank_script_arms(index, query, category="book", depth=3)

    assert tuple(arms1.keys()) == ARM_NAMES
    assert arms1 == arms2  # deterministic (epsilon=0)
    for vals in arms1.values():
        assert len(vals) == 3
        assert len(set(vals)) == 3
    assert arms1["raw_global"][0] == "p0"
    assert arms1["ctx_global"][0] == "p1"
    # Without MMR, book near-twins p1 and p2 take top 2 spots; MMR pushes twin p2 down.
    assert arms1["soft_hybrid"][:2] == ["p1", "p2"]
    assert arms1["soft_hybrid_mmr"][0] == "p1"
    assert arms1["soft_hybrid_mmr"][1] != "p2"


def test_rank_script_arms_bad_depth_raises() -> None:
    index = CatalogIndex(
        ids=["p0"],
        names=["P0"],
        categories=["book"],
        prices=[10.0],
        emb_raw=np.array([[1.0, 0.0]], dtype=np.float32),
        emb_ctx=np.array([[1.0, 0.0]], dtype=np.float32),
        emb_centered=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    query = np.array([1.0, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="depth"):
        rank_script_arms(index, query, category="book", depth=0)


def test_convert_dev_pool_to_golden(tmp_path: Path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    eval_dir = tmp_path / "data" / "evaluation"
    raw_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)

    (raw_dir / "products_raw.json").write_text(
        json.dumps(
            [
                {
                    "id": "p1",
                    "name": "How to Read",
                    "category": "book",
                    "price": 12.5,
                    "description": "Practical guide",
                },
                {
                    "id": "p2",
                    "name": "Daily Journal",
                    "category": "book",
                    "price": 9.0,
                    "description": "Notebook",
                },
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "scripts_raw.json").write_text(
        json.dumps(
            [
                {
                    "id": "dev-01",
                    "split": "dev",
                    "category": "book",
                    "hook": "Cách đọc sách hiệu quả",
                    "scenes": ["Mở sách ghi chú"],
                    "voiceover": "Đọc ít nhớ sâu.",
                    "visual_cue": "Sách và bút",
                },
                {
                    "id": "feed-01",
                    "split": "feed",
                    "category": "book",
                    "hook": "Một kịch bản feed khác",
                    "scenes": ["Cảnh feed khác"],
                    "voiceover": "Nội dung tách biệt.",
                    "visual_cue": "Bàn làm việc",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_labeling_json(
        {
            "split": "dev",
            "rubric": "docs/labeling_rubric.md",
            "scripts": [
                {
                    "script_id": "dev-01",
                    "category": "book",
                    "hook": "Cách đọc sách hiệu quả",
                    "scenes": ["Mở sách ghi chú"],
                    "voiceover": "Đọc ít nhớ sâu.",
                    "candidates": [
                        {
                            "product_id": "p1",
                            "name": "How to Read",
                            "category": "book",
                            "price": 12.5,
                            "description": "Practical guide",
                            "rel": 2,
                        },
                        {
                            "product_id": "p2",
                            "name": "Daily Journal",
                            "category": "book",
                            "price": 9.0,
                            "description": "Notebook",
                            "rel": 1,
                        },
                    ],
                }
            ],
        },
        eval_dir / "blind_pool_dev.json",
    )

    out = convert_dev_pool_to_golden(root=tmp_path)
    assert out == eval_dir / "golden_dev.json"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == {
        "split": "dev",
        "n_scripts": 1,
        "rubric": "docs/labeling_rubric.md",
        "labels": {"dev-01": {"p1": 2, "p2": 1}},
    }

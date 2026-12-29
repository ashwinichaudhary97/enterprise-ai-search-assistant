import numpy as np
import pandas as pd
import pytest

from src.hybrid import (
    attach_chunk_metadata,
    hybrid_search,
    reciprocal_rank_fusion,
)


def ranking(chunk_ids):
    return pd.DataFrame(
        {
            "chunk_id": pd.Series(chunk_ids, dtype="object"),
            "rank": np.arange(1, len(chunk_ids) + 1),
            "score": np.arange(
                len(chunk_ids),
                0,
                -1,
                dtype=float,
            ),
        }
    )


def test_rrf_combines_shared_candidates():
    dense = ranking(["a", "b", "c"])
    lexical = ranking(["d", "b", "a"])

    results = reciprocal_rank_fusion(dense, lexical)

    assert results["chunk_id"].tolist() == ["a", "b", "d", "c"]

    scores = results.set_index("chunk_id")["score"]

    assert scores["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["d"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)


def test_rrf_ignores_raw_scores():
    dense = ranking(["a", "b"])
    lexical = ranking(["b", "c"])

    before = reciprocal_rank_fusion(dense, lexical)

    dense["score"] *= 1000
    lexical["score"] *= 0.001

    after = reciprocal_rank_fusion(dense, lexical)

    pd.testing.assert_frame_equal(before, after)


def test_rrf_candidate_depth_and_deduplication():
    dense = ranking([f"d{i}" for i in range(100)])
    lexical = ranking([f"b{i}" for i in range(100)])

    results = reciprocal_rank_fusion(dense, lexical)

    assert len(results) == 100
    assert results["chunk_id"].is_unique
    assert results["rank"].tolist() == list(range(1, 101))
    assert results["score"].is_monotonic_decreasing


def test_rrf_handles_empty_rankings():
    dense = ranking(["a", "b"])
    empty = ranking([])

    results = reciprocal_rank_fusion(dense, empty)

    assert results["chunk_id"].tolist() == ["a", "b"]

    assert reciprocal_rank_fusion(empty, empty).empty


def test_rrf_deterministic_tie_breaking():
    dense = ranking(["b"])
    lexical = ranking(["a"])

    results = reciprocal_rank_fusion(dense, lexical)

    assert results["chunk_id"].tolist() == ["a", "b"]


def test_rrf_weighting():
    dense = ranking(["a"])
    lexical = ranking(["b"])

    results = reciprocal_rank_fusion(
        dense,
        lexical,
        bm25_weight=2.0,
    )

    assert results["chunk_id"].tolist() == ["b", "a"]


def test_rrf_rejects_invalid_rankings():
    valid = ranking(["a", "b"])

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(ranking(["a", "a"]), valid)

    invalid = valid.copy()
    invalid["rank"] = [1, 3]

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(invalid, valid)

    oversized = ranking([str(i) for i in range(101)])

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(oversized, valid)


def test_rrf_rejects_invalid_parameters():
    valid = ranking(["a"])

    for parameters in (
        {"top_k": 0},
        {"top_k": 101},
        {"smoothing": 0},
        {"dense_weight": -1},
        {"bm25_weight": float("nan")},
    ):
        with pytest.raises(ValueError):
            reciprocal_rank_fusion(
                valid,
                valid,
                **parameters,
            )


def test_attach_chunk_metadata():
    chunks = pd.DataFrame(
        {
            "chunk_id": ["a", "b"],
            "doc_id": ["d1", "d2"],
            "content": ["first", "second"],
        }
    ).set_index("chunk_id")

    results = attach_chunk_metadata(
        ranking(["b", "a"]),
        chunks,
    )

    assert results["doc_id"].tolist() == ["d2", "d1"]
    assert results["content"].tolist() == ["second", "first"]
    assert results["rank"].tolist() == [1, 2]


def test_hybrid_search_uses_fixed_candidate_depth(monkeypatch):
    chunks = pd.DataFrame(
        {
            "chunk_id": ["a", "b", "c"],
            "doc_id": ["d1", "d2", "d3"],
            "content": ["first", "second", "third"],
        }
    )

    def fake_dense(model, index, metadata, query, top_k):
        assert top_k == 100
        return ranking(["a", "b"])

    def fake_bm25(index, metadata, query, top_k):
        assert top_k == 100
        return ranking(["b", "c"])

    monkeypatch.setattr(
        "src.hybrid.dense_search",
        fake_dense,
    )

    monkeypatch.setattr(
        "src.hybrid.bm25_search",
        fake_bm25,
    )

    results = hybrid_search(
        None,
        None,
        None,
        chunks,
        chunks.set_index("chunk_id"),
        "test query",
        top_k=1,
    )

    assert results["chunk_id"].tolist() == ["b"]
    assert results["doc_id"].tolist() == ["d2"]

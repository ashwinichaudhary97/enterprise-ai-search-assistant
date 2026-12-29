from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.reranking import (
    build_reranker_pairs,
    rank_by_scores,
    rerank_candidates,
    score_pairs,
)


@pytest.fixture
def candidates():
    return pd.DataFrame(
        {
            "chunk_id": ["a::0", "b::0", "a::1"],
            "doc_id": ["a", "b", "a"],
            "title": ["Title A", "Title B", "Title A"],
            "content": ["First passage", "Second passage", "Third passage"],
            "score": [0.05, 0.04, 0.03],
            "rank": [1, 2, 3],
        }
    )


def test_pair_construction(candidates):
    pairs = build_reranker_pairs("Find evidence", candidates)

    assert pairs == [
        ("Find evidence", "Title A\n\nFirst passage"),
        ("Find evidence", "Title B\n\nSecond passage"),
        ("Find evidence", "Title A\n\nThird passage"),
    ]


def test_reranking_preserves_candidate_set(candidates):
    result = rank_by_scores(
        candidates,
        np.array([0.1, 0.9, 0.5]),
    )

    assert result["chunk_id"].tolist() == ["b::0", "a::1", "a::0"]
    assert result["rank"].tolist() == [1, 2, 3]
    assert set(result["chunk_id"]) == set(candidates["chunk_id"])
    assert result["doc_id"].tolist() == ["b", "a", "a"]


def test_original_ranking_is_preserved_as_metadata(candidates):
    original = candidates.copy(deep=True)

    result = rank_by_scores(
        candidates,
        np.array([0.1, 0.9, 0.5]),
    )

    assert result["retrieval_rank"].tolist() == [2, 3, 1]
    assert result["retrieval_score"].tolist() == [0.04, 0.03, 0.05]

    pd.testing.assert_frame_equal(candidates, original)


def test_equal_scores_preserve_original_order(candidates):
    result = rank_by_scores(
        candidates,
        np.array([0.5, 0.5, 0.5]),
    )

    assert result["chunk_id"].tolist() == candidates["chunk_id"].tolist()


def test_empty_candidates_skip_inference(candidates):
    model = Mock()

    result = rerank_candidates(
        model,
        "Find evidence",
        candidates.iloc[:0],
    )

    assert result.empty
    assert "retrieval_rank" in result.columns
    model.predict.assert_not_called()


def test_online_reranking_uses_model_scores(candidates):
    model = Mock()
    model.predict.return_value = np.array([-2.0, 4.0, 1.0])

    result = rerank_candidates(
        model,
        "Find evidence",
        candidates,
        batch_size=8,
    )

    model.predict.assert_called_once_with(
        build_reranker_pairs("Find evidence", candidates),
        batch_size=8,
        show_progress_bar=False,
    )

    assert result["chunk_id"].tolist() == ["b::0", "a::1", "a::0"]
    assert result["score"].tolist() == [4.0, 1.0, -2.0]


def test_invalid_query_rejected(candidates):
    with pytest.raises(ValueError, match="Query"):
        build_reranker_pairs("  ", candidates)


def test_duplicate_chunks_rejected(candidates):
    candidates.loc[1, "chunk_id"] = candidates.loc[0, "chunk_id"]

    with pytest.raises(ValueError, match="unique"):
        build_reranker_pairs("Find evidence", candidates)


def test_invalid_ranks_rejected(candidates):
    candidates["rank"] = [1, 3, 4]

    with pytest.raises(ValueError, match="ranks"):
        rank_by_scores(candidates, np.ones(3))


def test_candidate_limit_enforced(candidates):
    oversized = pd.concat(
        [candidates] * 34,
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="depth"):
        build_reranker_pairs("Find evidence", oversized)


def test_missing_metadata_rejected(candidates):
    with pytest.raises(ValueError, match="columns"):
        build_reranker_pairs(
            "Find evidence",
            candidates.drop(columns=["content"]),
        )


def test_score_count_mismatch_rejected(candidates):
    with pytest.raises(ValueError, match="count"):
        rank_by_scores(candidates, np.ones(2))


def test_nonfinite_scores_rejected(candidates):
    with pytest.raises(ValueError, match="finite"):
        rank_by_scores(
            candidates,
            np.array([0.1, np.nan, 0.5]),
        )


def test_invalid_model_output_rejected():
    model = Mock()
    model.predict.return_value = np.array([[1.0, 2.0]])

    with pytest.raises(ValueError, match="one relevance score"):
        score_pairs(model, [("query", "passage")])


def test_invalid_batch_size_rejected():
    model = Mock()

    with pytest.raises(ValueError, match="Batch size"):
        score_pairs(
            model,
            [("query", "passage")],
            batch_size=0,
        )

    model.predict.assert_not_called()

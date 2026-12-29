import numpy as np
import pandas as pd
import pytest

from src.lexical import (
    bm25_search,
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    tokenize_chunks,
)


@pytest.fixture(scope="module")
def lexical_fixture():
    chunks = pd.DataFrame(
        {
            "chunk_id": ["c1", "c2", "c3", "c4"],
            "record_id": ["r1", "r2", "r3", "r4"],
            "doc_id": ["d1", "d2", "d3", "d4"],
            "source_type": ["jira", "github", "slack", "gmail"],
            "title": [
                "Database migration",
                "Deployment",
                "Incident response",
                "Employee onboarding",
            ],
            "content": [
                "Schema validation and migration completed.",
                "Production deployment completed.",
                "Rollback and incident investigation.",
                "Payroll and employee documentation.",
            ],
        }
    )

    index = build_bm25_index(tokenize_chunks(chunks))

    return index, chunks


def test_lexical_relevance(lexical_fixture):
    index, chunks = lexical_fixture

    results = bm25_search(index, chunks, "database migration")

    assert results.iloc[0]["doc_id"] == "d1"
    assert results.iloc[0]["rank"] == 1


def test_zero_score_candidates_excluded(lexical_fixture):
    index, chunks = lexical_fixture

    results = bm25_search(index, chunks, "migration")

    assert len(results) == 1
    assert (results["score"] > 0).all()


def test_no_matching_documents(lexical_fixture):
    index, chunks = lexical_fixture

    results = bm25_search(index, chunks, "astronomy")

    assert results.empty
    assert {"chunk_id", "doc_id", "score", "rank"}.issubset(results.columns)


def test_ranked_metadata_contract(lexical_fixture):
    index, chunks = lexical_fixture

    results = bm25_search(index, chunks, "completed")

    assert results["chunk_id"].is_unique
    assert results["score"].is_monotonic_decreasing
    assert results["rank"].tolist() == list(range(1, len(results) + 1))
    assert set(chunks.columns).issubset(results.columns)


def test_top_k_limit(lexical_fixture):
    index, chunks = lexical_fixture

    results = bm25_search(index, chunks, "completed", top_k=1)

    assert len(results) == 1

    for invalid_k in (0, 101):
        with pytest.raises(ValueError):
            bm25_search(index, chunks, "completed", top_k=invalid_k)


def test_empty_query_rejected(lexical_fixture):
    index, chunks = lexical_fixture

    with pytest.raises(ValueError):
        bm25_search(index, chunks, "   ")


def test_metadata_count_mismatch(lexical_fixture):
    index, chunks = lexical_fixture

    with pytest.raises(ValueError):
        bm25_search(index, chunks.iloc[:-1], "migration")


def test_duplicate_chunk_ids_rejected(lexical_fixture):
    _, chunks = lexical_fixture

    duplicate = pd.concat([chunks, chunks.iloc[:1]], ignore_index=True)

    with pytest.raises(ValueError):
        tokenize_chunks(duplicate)


def test_index_persistence(lexical_fixture, tmp_path):
    index, chunks = lexical_fixture

    before = bm25_search(index, chunks, "completed")

    save_bm25_index(index, tmp_path / "bm25")

    restored = load_bm25_index(tmp_path / "bm25", chunks)

    after = bm25_search(restored, chunks, "completed")

    assert before["chunk_id"].tolist() == after["chunk_id"].tolist()

    np.testing.assert_allclose(
        before["score"].to_numpy(),
        after["score"].to_numpy(),
    )

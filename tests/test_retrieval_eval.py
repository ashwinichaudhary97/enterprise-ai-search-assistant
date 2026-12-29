"""Correctness tests for document-level retrieval evaluation."""

import json

import pandas as pd
import pytest

from evaluation.retrieval_eval import (
    eligible_questions,
    evaluate_rankings,
    evaluate_retriever,
    ranked_document_ids,
    save_evaluation,
)


@pytest.fixture
def questions():
    return pd.DataFrame(
        [
            {
                "question_id": "q1",
                "question_type": "basic",
                "question": "Find the deployment.",
                "expected_doc_ids": ["d1", "d2"],
            },
            {
                "question_id": "q2",
                "question_type": "semantic",
                "question": "Find the incident.",
                "expected_doc_ids": ["d3"],
            },
            {
                "question_id": "q3",
                "question_type": "info_not_found",
                "question": "Find an unknown event.",
                "expected_doc_ids": [],
            },
        ]
    )


def test_document_deduplication_preserves_rank():
    chunks = pd.DataFrame({"doc_id": ["d2", "d2", "d1", "d3", "d1"]})

    assert ranked_document_ids(chunks) == ["d2", "d1", "d3"]


def test_candidate_depth_is_enforced():
    chunks = pd.DataFrame({"doc_id": [f"d{i}" for i in range(101)]})

    with pytest.raises(ValueError, match="candidate depth"):
        ranked_document_ids(chunks)


def test_questions_without_evidence_are_excluded(questions):
    eligible = eligible_questions(questions)

    assert eligible["question_id"].tolist() == ["q1", "q2"]


def test_known_metric_values(questions):
    results = evaluate_rankings(
        questions,
        {
            "q1": ["d1", "unrelated", "d2"],
            "q2": ["unrelated", "d3"],
        },
    ).set_index("question_id")

    first = results.loc["q1"]

    assert first["recall@5"] == pytest.approx(1.0)
    assert first["precision@5"] == pytest.approx(0.4)
    assert first["hit_rate@5"] == pytest.approx(1.0)
    assert first["mrr@5"] == pytest.approx(1.0)
    assert first["ndcg@5"] == pytest.approx(0.919720789)

    assert results.loc["q2", "mrr@5"] == pytest.approx(0.5)


def test_cutoff_and_partial_evidence(questions):
    results = evaluate_rankings(
        questions,
        {
            "q1": ["d1"],
            "q2": ["x1", "x2", "x3", "x4", "x5", "d3"],
        },
    ).set_index("question_id")

    assert results.loc["q1", "recall@100"] == pytest.approx(0.5)
    assert results.loc["q1", "missing_doc_ids"] == ["d2"]

    assert results.loc["q2", "recall@5"] == 0.0
    assert results.loc["q2", "recall@10"] == 1.0
    assert results.loc["q2", "mrr@10"] == pytest.approx(1 / 6)


def test_empty_retrieval_receives_zero_metrics(questions):
    results = evaluate_rankings(
        questions,
        {"q1": [], "q2": []},
    )

    assert (results["recall@100"] == 0).all()
    assert (results["ndcg@10"] == 0).all()
    assert (results["hit_rate@5"] == 0).all()
    assert len(results) == 2


def test_missing_query_ranking_is_rejected(questions):
    with pytest.raises(ValueError, match="question IDs"):
        evaluate_rankings(questions, {"q1": ["d1"]})


def test_duplicate_document_ranking_is_rejected(questions):
    with pytest.raises(ValueError, match="deduplicated"):
        evaluate_rankings(
            questions,
            {"q1": ["d1", "d1"], "q2": []},
        )


def test_retriever_evaluation_and_category_aggregation(questions):
    calls = []

    def retrieve(query):
        calls.append(query)

        if query == "Find the deployment.":
            return pd.DataFrame({"doc_id": ["d1", "d1", "d2"]})

        return pd.DataFrame({"doc_id": ["unrelated"]})

    aggregate, categories, per_query = evaluate_retriever(
        questions,
        retrieve,
    )

    assert len(calls) == 2
    assert aggregate["total_questions"] == 3
    assert aggregate["evaluated_questions"] == 2
    assert aggregate["excluded_questions"] == 1

    assert aggregate["recall@5"] == pytest.approx(0.5)
    assert aggregate["mean_retrieved_chunks"] == pytest.approx(2.0)
    assert aggregate["mean_unique_retrieved_documents"] == pytest.approx(1.5)

    assert aggregate["p50_latency_ms"] >= 0
    assert aggregate["p95_latency_ms"] >= aggregate["p50_latency_ms"]

    categories = categories.set_index("question_type")

    assert categories.loc["basic", "recall@5"] == 1.0
    assert categories.loc["semantic", "recall@5"] == 0.0

    assert per_query["retrieved_chunks"].tolist() == [3, 1]


def test_evaluation_artifact_persistence(questions, tmp_path):
    def retrieve(query):
        return pd.DataFrame({"doc_id": ["d1", "d2"]})

    aggregate, categories, per_query = evaluate_retriever(
        questions,
        retrieve,
    )

    save_evaluation(
        tmp_path,
        aggregate,
        categories,
        per_query,
    )

    saved = json.loads((tmp_path / "aggregate_metrics.json").read_text(encoding="utf-8"))

    assert saved == aggregate

    assert len(pd.read_csv(tmp_path / "category_metrics.csv")) == len(categories)

    restored = pd.read_parquet(tmp_path / "per_query_metrics.parquet")

    assert restored["question_id"].tolist() == (per_query["question_id"].tolist())

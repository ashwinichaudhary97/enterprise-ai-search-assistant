"""Document-level retrieval evaluation for EnterpriseRAG-Bench."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter

import ir_measures
import numpy as np
import pandas as pd
from ir_measures import RR, P, R, Success, nDCG

from src.retrieval import CANDIDATE_K

CUTOFFS = (5, 10, 20, 50, 100)

METRICS = {
    f"{name}@{k}": measure @ k
    for k in CUTOFFS
    for name, measure in (
        ("recall", R),
        ("precision", P),
        ("hit_rate", Success),
        ("mrr", RR),
        ("ndcg", nDCG),
    )
}

REQUIRED_QUESTION_COLUMNS = {
    "question_id",
    "question_type",
    "question",
    "expected_doc_ids",
}


def eligible_questions(questions: pd.DataFrame) -> pd.DataFrame:
    """Select questions with annotated document-level evidence."""
    missing = REQUIRED_QUESTION_COLUMNS - set(questions.columns)

    if missing:
        raise ValueError(f"Missing question columns: {sorted(missing)}")

    if questions["question_id"].isna().any():
        raise ValueError("Missing question identifiers.")

    if not questions["question_id"].is_unique:
        raise ValueError("Duplicate question identifiers.")

    if questions["expected_doc_ids"].isna().any():
        raise ValueError("Missing evidence annotations.")

    if questions["question_type"].isna().any():
        raise ValueError("Missing question categories.")

    eligible = questions.loc[questions["expected_doc_ids"].map(len) > 0].copy()

    if eligible.empty:
        raise ValueError("No retrieval-eligible questions.")

    return eligible.reset_index(drop=True)


def ranked_document_ids(ranked_chunks: pd.DataFrame) -> list[str]:
    """Deduplicate original document IDs while preserving chunk rank."""
    if "doc_id" not in ranked_chunks.columns:
        raise ValueError("Retrieval results require doc_id.")

    if len(ranked_chunks) > CANDIDATE_K:
        raise ValueError("Retrieval exceeded the fixed candidate depth.")

    if ranked_chunks["doc_id"].isna().any():
        raise ValueError("Missing retrieved document identifiers.")

    return ranked_chunks["doc_id"].drop_duplicates().tolist()


def evaluate_rankings(
    questions: pd.DataFrame,
    rankings: Mapping[str, list[str]],
) -> pd.DataFrame:
    """Calculate per-query metrics using standard IR measures."""
    eligible = eligible_questions(questions)

    expected_ids = set(eligible["question_id"])

    if set(rankings) != expected_ids:
        raise ValueError("Rankings must match all retrieval-eligible question IDs.")

    qrels = []
    run = []
    rows = []

    for question in eligible.itertuples(index=False):
        qid = question.question_id
        relevant = set(question.expected_doc_ids)
        retrieved = rankings[qid]

        if len(retrieved) > CANDIDATE_K:
            raise ValueError("Document ranking exceeds candidate depth.")

        if len(retrieved) != len(set(retrieved)):
            raise ValueError("Document rankings must be deduplicated.")

        qrels.extend(ir_measures.Qrel(qid, doc_id, 1) for doc_id in sorted(relevant))

        # Rank-derived scores preserve the supplied ranking exactly.
        run.extend(
            ir_measures.ScoredDoc(
                qid,
                doc_id,
                float(CANDIDATE_K - position),
            )
            for position, doc_id in enumerate(retrieved)
        )

        rows.append(
            {
                "question_id": qid,
                "question_type": question.question_type,
                "expected_documents": len(relevant),
                "unique_retrieved_documents": len(retrieved),
                "retrieved_doc_ids": retrieved,
                "missing_doc_ids": sorted(relevant - set(retrieved)),
            }
        )

    # Include zero-result queries even if a provider omits them.
    scores = {qid: dict.fromkeys(METRICS, 0.0) for qid in expected_ids}

    metric_names = {str(measure): name for name, measure in METRICS.items()}

    if run:
        for result in ir_measures.iter_calc(
            list(METRICS.values()),
            qrels,
            run,
        ):
            scores[result.query_id][metric_names[str(result.measure)]] = float(result.value)

    for row in rows:
        row.update(scores[row["question_id"]])

    return pd.DataFrame(rows)


def summarize_results(
    per_query: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Aggregate macro-average metrics and latency statistics."""
    if per_query.empty:
        raise ValueError("Cannot summarize empty evaluation results.")

    metric_columns = list(METRICS)

    aggregate = {
        "evaluated_questions": int(len(per_query)),
        **{name: float(per_query[name].mean()) for name in metric_columns},
        "mean_unique_retrieved_documents": float(per_query["unique_retrieved_documents"].mean()),
    }

    if "latency_ms" in per_query.columns:
        latencies = per_query["latency_ms"].to_numpy()

        aggregate.update(
            {
                "mean_latency_ms": float(np.mean(latencies)),
                "p50_latency_ms": float(np.percentile(latencies, 50)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
            }
        )

    category_metrics = per_query.groupby("question_type", sort=True)[metric_columns].mean()

    category_metrics.insert(
        0,
        "evaluated_questions",
        per_query.groupby("question_type").size(),
    )

    return aggregate, category_metrics.reset_index()


def evaluate_retriever(
    questions: pd.DataFrame,
    retrieve: Callable[[str], pd.DataFrame],
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Evaluate sequential retrieval calls and record query latency."""
    eligible = eligible_questions(questions)

    rankings = {}
    latencies = {}
    candidate_counts = {}

    for question in eligible.itertuples(index=False):
        start = perf_counter()

        ranked_chunks = retrieve(question.question)

        latency_ms = (perf_counter() - start) * 1000

        qid = question.question_id

        rankings[qid] = ranked_document_ids(ranked_chunks)
        latencies[qid] = latency_ms
        candidate_counts[qid] = len(ranked_chunks)

    per_query = evaluate_rankings(eligible, rankings)

    per_query["latency_ms"] = per_query["question_id"].map(latencies)
    per_query["retrieved_chunks"] = per_query["question_id"].map(candidate_counts)

    aggregate, by_category = summarize_results(per_query)

    aggregate.update(
        {
            "total_questions": int(len(questions)),
            "excluded_questions": int(len(questions) - len(eligible)),
            "candidate_k": CANDIDATE_K,
            "evaluation_cutoffs": list(CUTOFFS),
            "mean_retrieved_chunks": float(per_query["retrieved_chunks"].mean()),
        }
    )

    return aggregate, by_category, per_query


def save_evaluation(
    directory: Path,
    aggregate: dict,
    by_category: pd.DataFrame,
    per_query: pd.DataFrame,
) -> None:
    """Persist evaluation results for comparison and failure analysis."""
    directory.mkdir(parents=True, exist_ok=True)

    (directory / "aggregate_metrics.json").write_text(
        json.dumps(aggregate, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    by_category.to_csv(
        directory / "category_metrics.csv",
        index=False,
    )

    per_query.to_parquet(
        directory / "per_query_metrics.parquet",
        index=False,
    )

"""Hybrid retrieval using reciprocal rank fusion."""

import math

import numpy as np
import pandas as pd

from src.lexical import bm25_search
from src.retrieval import CANDIDATE_K, dense_search

RRF_K = 60
DENSE_WEIGHT = 1.0
BM25_WEIGHT = 1.0


def _rank_contributions(
    results: pd.DataFrame,
    weight: float,
    smoothing: int,
) -> pd.DataFrame:
    required = {"chunk_id", "rank"}

    if not required.issubset(results.columns):
        raise ValueError("Rankings require chunk_id and rank columns.")

    if len(results) > CANDIDATE_K:
        raise ValueError("Input ranking exceeds candidate depth.")

    if results["chunk_id"].isna().any():
        raise ValueError("Missing chunk IDs in ranking.")

    if not results["chunk_id"].is_unique:
        raise ValueError("Duplicate chunk IDs in ranking.")

    expected_ranks = np.arange(1, len(results) + 1)

    if not np.array_equal(
        results["rank"].to_numpy(),
        expected_ranks,
    ):
        raise ValueError("Input ranks must be consecutive and ordered.")

    return results[["chunk_id", "rank"]].assign(contribution=weight / (smoothing + results["rank"]))


def reciprocal_rank_fusion(
    dense_results: pd.DataFrame,
    lexical_results: pd.DataFrame,
    top_k: int = CANDIDATE_K,
    smoothing: int = RRF_K,
    dense_weight: float = DENSE_WEIGHT,
    bm25_weight: float = BM25_WEIGHT,
) -> pd.DataFrame:
    """Fuse chunk rankings without comparing raw retrieval scores."""
    if not 1 <= top_k <= CANDIDATE_K:
        raise ValueError(f"top_k must be between 1 and {CANDIDATE_K}.")

    if smoothing <= 0:
        raise ValueError("RRF smoothing must be positive.")

    weights = (dense_weight, bm25_weight)

    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Fusion weights must be finite and positive.")

    dense = _rank_contributions(
        dense_results,
        dense_weight,
        smoothing,
    )

    lexical = _rank_contributions(
        lexical_results,
        bm25_weight,
        smoothing,
    )

    contributions = pd.concat(
        [dense, lexical],
        ignore_index=True,
    )

    fused = (
        contributions.groupby(
            "chunk_id",
            as_index=False,
            sort=False,
        )
        .agg(
            score=("contribution", "sum"),
            best_rank=("rank", "min"),
        )
        .sort_values(
            ["score", "best_rank", "chunk_id"],
            ascending=[False, True, True],
        )
        .head(top_k)
        .reset_index(drop=True)
    )

    fused["rank"] = np.arange(1, len(fused) + 1)

    return fused[["chunk_id", "score", "rank"]]


def attach_chunk_metadata(
    ranking: pd.DataFrame,
    chunks_by_id: pd.DataFrame,
) -> pd.DataFrame:
    """Restore metadata from a pre-indexed chunk table."""
    if chunks_by_id.index.name != "chunk_id":
        raise ValueError("Metadata must be indexed by chunk_id.")

    if not chunks_by_id.index.is_unique:
        raise ValueError("Metadata chunk IDs must be unique.")

    results = chunks_by_id.loc[ranking["chunk_id"].tolist()].reset_index()

    results["score"] = ranking["score"].to_numpy()
    results["rank"] = ranking["rank"].to_numpy()

    return results


def hybrid_search(
    model,
    dense_index,
    lexical_index,
    chunks: pd.DataFrame,
    chunks_by_id: pd.DataFrame,
    query: str,
    top_k: int = CANDIDATE_K,
    smoothing: int = RRF_K,
    dense_weight: float = DENSE_WEIGHT,
    bm25_weight: float = BM25_WEIGHT,
) -> pd.DataFrame:
    """Retrieve dense and lexical candidates, then fuse their ranks."""
    dense_results = dense_search(
        model,
        dense_index,
        chunks,
        query,
        top_k=CANDIDATE_K,
    )

    lexical_results = bm25_search(
        lexical_index,
        chunks,
        query,
        top_k=CANDIDATE_K,
    )

    ranking = reciprocal_rank_fusion(
        dense_results,
        lexical_results,
        top_k=top_k,
        smoothing=smoothing,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
    )

    return attach_chunk_metadata(
        ranking,
        chunks_by_id,
    )

"""Ranked dense retrieval over enterprise document chunks."""

import numpy as np

from src.embeddings import embed_queries

CANDIDATE_K = 100


def search_vectors(index, chunks, query_vectors, top_k=CANDIDATE_K):
    """Retrieve ranked chunks for one or more query embeddings."""
    if not 1 <= top_k <= CANDIDATE_K:
        raise ValueError("Invalid retrieval depth.")

    if index.ntotal == 0:
        raise ValueError("Cannot search an empty index.")

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata row counts differ.")

    query_vectors = np.ascontiguousarray(
        query_vectors,
        dtype=np.float32,
    )

    if query_vectors.ndim != 2 or query_vectors.shape[1] != index.d:
        raise ValueError("Invalid query embedding dimensions.")

    if not np.isfinite(query_vectors).all():
        raise ValueError("Query embeddings contain nonfinite values.")

    if not np.allclose(
        np.linalg.norm(query_vectors, axis=1),
        1.0,
        atol=1e-4,
    ):
        raise ValueError("Query embeddings must be L2-normalized.")

    scores, positions = index.search(
        query_vectors,
        min(top_k, index.ntotal),
    )

    results = []

    for query_scores, query_positions in zip(
        scores,
        positions,
        strict=True,
    ):
        valid = query_positions >= 0

        ranked = chunks.iloc[query_positions[valid]].copy()
        ranked = ranked.reset_index(drop=True)

        ranked["score"] = query_scores[valid]
        ranked["rank"] = np.arange(1, len(ranked) + 1)

        results.append(ranked)

    return results


def dense_search(model, index, chunks, query, top_k=CANDIDATE_K):
    """Embed a query and return its ranked candidate chunks."""
    query_vectors = embed_queries(model, [query])

    return search_vectors(
        index,
        chunks,
        query_vectors,
        top_k=top_k,
    )[0]

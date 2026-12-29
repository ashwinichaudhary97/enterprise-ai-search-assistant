"""BM25 lexical retrieval over shared enterprise chunk metadata."""

from pathlib import Path

import bm25s
import numpy as np
import pandas as pd

from src.retrieval import CANDIDATE_K

BM25_METHOD = "lucene"
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize_chunks(chunks: pd.DataFrame):
    """Tokenize chunk titles and content without stemming or stopwords."""
    required = {"chunk_id", "title", "content"}

    if chunks.empty or not required.issubset(chunks.columns):
        raise ValueError("Nonempty chunk metadata is required.")

    if chunks[list(required)].isna().any().any():
        raise ValueError("Chunk metadata contains missing values.")

    if not chunks["chunk_id"].is_unique:
        raise ValueError("Chunk IDs must be unique.")

    texts = (chunks["title"].astype(str) + "\n\n" + chunks["content"].astype(str)).tolist()

    return bm25s.tokenize(
        texts,
        lower=True,
        stopwords=None,
        stemmer=None,
        show_progress=False,
    )


def build_bm25_index(tokens) -> bm25s.BM25:
    """Build a corpus-specific sparse BM25 index."""
    if not tokens.ids:
        raise ValueError("Cannot index an empty token collection.")

    retriever = bm25s.BM25(
        method=BM25_METHOD,
        k1=BM25_K1,
        b=BM25_B,
    )

    retriever.index(tokens, show_progress=False)

    return retriever


def _validate_alignment(
    retriever: bm25s.BM25,
    chunks: pd.DataFrame,
) -> None:
    if chunks.empty or retriever.scores["num_docs"] != len(chunks):
        raise ValueError("BM25 index and metadata counts do not match.")

    if "chunk_id" not in chunks.columns:
        raise ValueError("Chunk IDs are required.")


def bm25_search(
    retriever: bm25s.BM25,
    chunks: pd.DataFrame,
    query: str,
    top_k: int = CANDIDATE_K,
) -> pd.DataFrame:
    """Retrieve up to 100 positively scored lexical candidates."""
    if not 1 <= top_k <= CANDIDATE_K:
        raise ValueError(f"top_k must be between 1 and {CANDIDATE_K}.")

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be nonempty.")

    _validate_alignment(retriever, chunks)

    query_tokens = bm25s.tokenize(
        [query],
        lower=True,
        stopwords=None,
        stemmer=None,
        show_progress=False,
    )

    if not query_tokens.ids[0]:
        results = chunks.iloc[:0].copy()
        results["score"] = np.array([], dtype=np.float32)
        results["rank"] = np.array([], dtype=np.int64)
        return results

    indices, scores = retriever.retrieve(
        query_tokens,
        k=min(top_k, len(chunks)),
        show_progress=False,
    )

    valid = (
        (indices[0] >= 0) & (indices[0] < len(chunks)) & np.isfinite(scores[0]) & (scores[0] > 0)
    )

    results = chunks.iloc[indices[0][valid]].copy().reset_index(drop=True)
    results["score"] = scores[0][valid]
    results["rank"] = np.arange(1, len(results) + 1)

    return results


def save_bm25_index(
    retriever: bm25s.BM25,
    directory: Path,
) -> None:
    """Persist a BM25 index using the library's native format."""
    directory.mkdir(parents=True, exist_ok=True)
    retriever.save(str(directory))


def load_bm25_index(
    directory: Path,
    chunks: pd.DataFrame,
) -> bm25s.BM25:
    """Load a trusted local BM25 index and validate metadata count."""
    retriever = bm25s.BM25.load(str(directory))
    _validate_alignment(retriever, chunks)

    return retriever

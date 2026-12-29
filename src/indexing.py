"""Exact FAISS indexing and artifact persistence."""

from pathlib import Path

import faiss
import numpy as np
import pandas as pd


def build_index(vectors):
    """Build an exact inner-product index from normalized vectors."""
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    if vectors.ndim != 2 or min(vectors.shape) == 0:
        raise ValueError("Expected a nonempty embedding matrix.")

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain nonfinite values.")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embeddings must be L2-normalized.")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index


def validate_index_metadata(index, chunks):
    """Ensure index rows correspond to unique chunk metadata."""
    required = {
        "chunk_id",
        "record_id",
        "doc_id",
        "source_type",
        "title",
        "content",
    }

    if not required.issubset(chunks.columns):
        raise ValueError("Required chunk metadata is missing.")

    if index.ntotal != len(chunks):
        raise ValueError("Index and metadata row counts differ.")

    if chunks["chunk_id"].isna().any():
        raise ValueError("Missing chunk identifiers.")

    if not chunks["chunk_id"].is_unique:
        raise ValueError("Duplicate chunk identifiers.")


def save_index(index, chunks, directory):
    """Persist the index and metadata in matching row order."""
    validate_index_metadata(index, chunks)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(directory / "index.faiss"))

    metadata = chunks.drop(
        columns=["embedding_text"],
        errors="ignore",
    )

    metadata.to_parquet(
        directory / "chunks.parquet",
        index=False,
    )


def load_index(directory):
    """Load trusted local index artifacts and matching metadata."""
    directory = Path(directory)

    index = faiss.read_index(str(directory / "index.faiss"))
    chunks = pd.read_parquet(directory / "chunks.parquet")

    validate_index_metadata(index, chunks)

    return index, chunks

import hashlib
import json
from pathlib import Path

import pandas as pd

CORPUS_COLUMNS = {
    "record_id",
    "doc_id",
    "source_type",
    "title",
    "content",
}


def id_fingerprint(ids):
    """Return a deterministic fingerprint of a collection of identifiers."""
    serialized = json.dumps(
        sorted(ids),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_corpus(corpus, expected_size):
    """Validate document schema, identity and required text fields."""
    if set(corpus.columns) != CORPUS_COLUMNS:
        raise ValueError("Unexpected corpus schema.")

    if len(corpus) != expected_size:
        raise ValueError("Unexpected corpus size.")

    if corpus[["record_id", "doc_id"]].isna().any().any():
        raise ValueError("Missing document identifiers.")

    if not corpus["record_id"].is_unique:
        raise ValueError("Duplicate internal record identifiers.")

    for column in sorted(CORPUS_COLUMNS):
        if corpus[column].fillna("").str.strip().eq("").any():
            raise ValueError(f"Empty values in {column}.")


def load_corpus(path: Path, expected_size: int) -> pd.DataFrame:
    """Load and validate a prepared corpus."""
    corpus = pd.read_parquet(path)
    validate_corpus(corpus, expected_size)
    return corpus


def validate_nested_corpora(smaller, larger):
    """Verify that shared records retain identical content and metadata."""
    smaller_ids = set(smaller["record_id"])
    larger_ids = set(larger["record_id"])

    if not smaller_ids < larger_ids:
        raise ValueError("Corpora are not strictly nested.")

    shared = larger.loc[larger["record_id"].isin(smaller_ids)]

    pd.testing.assert_frame_equal(
        smaller.sort_values("record_id").reset_index(drop=True),
        shared.sort_values("record_id").reset_index(drop=True),
    )


def validate_question_splits(dev, heldout):
    """Verify unique and disjoint evaluation question identifiers."""
    for split in (dev, heldout):
        if split["question_id"].isna().any():
            raise ValueError("Missing question identifiers.")

        if not split["question_id"].is_unique:
            raise ValueError("Duplicate question identifiers.")

    if set(dev["question_id"]) & set(heldout["question_id"]):
        raise ValueError("Question splits overlap.")

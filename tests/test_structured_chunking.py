"""Correctness tests for alternative enterprise chunking."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from transformers import AutoTokenizer

from src.chunking import chunk_document
from src.structured_chunking import (
    _recover_spans,
    _source_separators,
    chunk_structured_corpus,
    chunk_structured_document,
)


@pytest.fixture(scope="module")
def tokenizer():
    config = json.loads(Path("evaluation/retrieval_config.json").read_text(encoding="utf-8"))

    return AutoTokenizer.from_pretrained(
        config["model_id"],
        revision=config["revision"],
        use_fast=True,
        trust_remote_code=False,
    )


def make_document(content, source="jira", title="Deployment status"):
    return {
        "record_id": "record_1",
        "doc_id": "doc_1",
        "source_type": source,
        "title": title,
        "content": content,
    }


def assert_valid_chunks(chunks, document, tokenizer):
    content = document["content"]

    assert chunks
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(content)

    for chunk in chunks:
        start = chunk["char_start"]
        end = chunk["char_end"]

        assert chunk["content"] == content[start:end]
        assert chunk["doc_id"] == document["doc_id"]
        assert chunk["record_id"] == document["record_id"]
        assert chunk["title"] == document["title"]

        assert (
            len(
                tokenizer.encode(
                    chunk["content"],
                    add_special_tokens=False,
                    verbose=False,
                )
            )
            <= 384
        )

        assert chunk["token_count"] == len(
            tokenizer.encode(
                chunk["embedding_text"],
                add_special_tokens=True,
                verbose=False,
            )
        )

        assert chunk["token_count"] <= 512

    for previous, current in zip(chunks, chunks[1:]):
        assert previous["char_start"] < current["char_start"] <= previous["char_end"]

        assert current["char_end"] > previous["char_end"]


def test_short_document_matches_baseline(tokenizer):
    document = make_document("The deployment succeeded.")

    baseline = chunk_document(document, tokenizer)

    for strategy in ("recursive", "source_aware"):
        chunks = chunk_structured_document(
            document,
            tokenizer,
            strategy=strategy,
        )

        assert len(chunks) == 1
        assert chunks[0]["content"] == baseline[0]["content"]
        assert chunks[0]["embedding_text"] == baseline[0]["embedding_text"]
        assert chunks[0]["fallback_reason"] is None


def test_recursive_preserves_paragraphs(tokenizer):
    content = "\n\n".join(
        f"Section {i}: " + "Deployment evidence is available. " * 35 for i in range(10)
    )

    document = make_document(content)

    chunks = chunk_structured_document(
        document,
        tokenizer,
    )

    assert len(chunks) > 1
    assert_valid_chunks(chunks, document, tokenizer)

    assert all(chunk["effective_strategy"] == "recursive" for chunk in chunks)


def test_repeated_text_alignment(tokenizer):
    document = make_document("Repeated deployment evidence. " * 500)

    chunks = chunk_structured_document(
        document,
        tokenizer,
    )

    assert_valid_chunks(chunks, document, tokenizer)

    assert chunks == chunk_structured_document(
        document,
        tokenizer,
    )


def test_serialized_email_preserves_original_text(tokenizer):
    emails = [
        f"From: sender{i}\\nSubject: Update {i}\\n\\n" + "Production deployment evidence. " * 50
        for i in range(8)
    ]

    content = json.dumps(emails)

    document = make_document(content, source="gmail")

    chunks = chunk_structured_document(
        document,
        tokenizer,
        strategy="source_aware",
    )

    assert_valid_chunks(chunks, document, tokenizer)
    assert any(r"\n" in chunk["content"] for chunk in chunks)


def test_transcript_boundaries(tokenizer):
    content = "\n".join(
        f"[00:{i:02d}] Speaker {i}: " + "The infrastructure migration was reviewed. " * 35
        for i in range(12)
    )

    document = make_document(
        content,
        source="fireflies",
    )

    chunks = chunk_structured_document(
        document,
        tokenizer,
        strategy="source_aware",
    )

    assert_valid_chunks(chunks, document, tokenizer)

    assert all(chunk["effective_strategy"] == "source_aware" for chunk in chunks)

    assert any(chunk["content"].startswith("\n[00:") for chunk in chunks[1:])


def test_slack_code_uses_generic_separators(tokenizer):
    content = (
        "Alice: Deployment update\n"
        "```python\n" + "status = {'result': 'success'}\n" * 150 + "```\nBob: Verified."
    )

    document = make_document(content, source="slack")

    assert _source_separators("slack", content) == []

    chunks = chunk_structured_document(
        document,
        tokenizer,
        strategy="source_aware",
    )

    assert_valid_chunks(chunks, document, tokenizer)


def test_oversized_section_and_long_title(tokenizer):
    document = make_document(
        "Infrastructure " * 1500,
        title="Production deployment " * 500,
    )

    chunks = chunk_structured_document(
        document,
        tokenizer,
        strategy="source_aware",
    )

    assert_valid_chunks(chunks, document, tokenizer)


def test_alignment_rejects_gaps_and_missing_suffix():
    assert _recover_spans("abcdef", ["ab", "ef"]) is None
    assert _recover_spans("abcdef", ["abc"]) is None

    assert _recover_spans(
        "abcdef",
        ["abcd", "cdef"],
    ) == [(0, 4), (2, 6)]


def test_explicit_fixed_fallback(tokenizer):
    document = make_document("Production deployment evidence. " * 300)

    with patch(
        "src.structured_chunking._recover_spans",
        return_value=None,
    ):
        chunks = chunk_structured_document(
            document,
            tokenizer,
        )

    assert_valid_chunks(chunks, document, tokenizer)

    assert all(
        chunk["effective_strategy"] == "fixed" and chunk["fallback_reason"] == "offset_alignment"
        for chunk in chunks
    )


def test_corpus_preserves_record_identity(tokenizer):
    document = make_document("Deployment completed.")

    variant = {
        **document,
        "record_id": "record_1__v2",
    }

    chunks = chunk_structured_corpus(
        pd.DataFrame([document, variant]),
        tokenizer,
        strategy="source_aware",
    )

    assert chunks["chunk_id"].is_unique
    assert chunks["record_id"].nunique() == 2
    assert chunks["doc_id"].nunique() == 1


def test_invalid_configuration_rejected(tokenizer):
    document = make_document("Deployment completed.")

    with pytest.raises(ValueError, match="Unknown chunking"):
        chunk_structured_document(
            document,
            tokenizer,
            strategy="unknown",
        )

    with pytest.raises(ValueError, match="Invalid chunk"):
        chunk_structured_document(
            document,
            tokenizer,
            chunk_size=64,
            overlap=64,
        )

    with pytest.raises(ValueError, match="nonempty"):
        chunk_structured_document(
            make_document(" "),
            tokenizer,
        )

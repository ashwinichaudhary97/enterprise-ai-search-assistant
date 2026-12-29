"""Essential retrieval correctness tests."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from transformers import AutoTokenizer

from src.chunking import chunk_corpus, chunk_document
from src.embeddings import (
    QUERY_INSTRUCTION,
    embed_documents,
    embed_queries,
)
from src.indexing import build_index, load_index, save_index
from src.retrieval import search_vectors


@pytest.fixture(scope="session")
def tokenizer():
    config = json.loads(Path("evaluation/retrieval_config.json").read_text(encoding="utf-8"))

    return AutoTokenizer.from_pretrained(
        config["model_id"],
        revision=config["revision"],
        use_fast=True,
        trust_remote_code=False,
    )


@pytest.fixture
def document():
    return {
        "record_id": "record_1",
        "doc_id": "doc_1",
        "source_type": "jira",
        "title": "Production deployment",
        "content": "The deployment completed successfully.",
    }


@pytest.fixture
def vectors():
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def metadata():
    return pd.DataFrame(
        [
            {
                "chunk_id": f"record_{i}::0",
                "record_id": f"record_{i}",
                "doc_id": f"doc_{i}",
                "source_type": "jira",
                "title": f"Document {i}",
                "content": f"Content {i}",
            }
            for i in range(3)
        ]
    )


def test_short_document_preserved(document, tokenizer):
    chunks = chunk_document(document, tokenizer)

    assert len(chunks) == 1
    assert chunks[0]["content"] == document["content"]
    assert chunks[0]["char_start"] == 0
    assert chunks[0]["char_end"] == len(document["content"])
    assert chunks[0]["doc_id"] == document["doc_id"]
    assert chunks[0]["chunk_id"] == "record_1::0"


def test_long_document_coverage_and_overlap(document, tokenizer):
    document["content"] = "Deployment status and infrastructure update. " * 250

    chunks = chunk_document(document, tokenizer)

    assert len(chunks) > 1
    assert chunks[0]["char_start"] == 0
    assert chunks[-1]["char_end"] == len(document["content"])

    for chunk in chunks:
        start = chunk["char_start"]
        end = chunk["char_end"]

        assert chunk["content"] == document["content"][start:end]
        assert chunk["token_count"] <= 512

    for previous, current in zip(chunks, chunks[1:]):
        assert current["char_start"] > previous["char_start"]
        assert current["char_start"] < previous["char_end"]


def test_long_title_respects_token_limit(document, tokenizer):
    document["title"] = "Infrastructure deployment " * 500
    document["content"] = "Production environment update. " * 300

    chunks = chunk_document(document, tokenizer)

    assert chunks
    assert all(chunk["token_count"] <= 512 for chunk in chunks)
    assert all(chunk["title"] == document["title"] for chunk in chunks)


def test_chunk_ids_preserve_record_identity(document, tokenizer):
    variant = {
        **document,
        "record_id": "record_1__v2",
    }

    chunks = chunk_corpus(
        pd.DataFrame([document, variant]),
        tokenizer,
    )

    assert len(chunks) == 2
    assert chunks["chunk_id"].is_unique
    assert chunks["doc_id"].nunique() == 1


def test_invalid_overlap_rejected(document, tokenizer):
    with pytest.raises(ValueError, match="Invalid chunk"):
        chunk_document(
            document,
            tokenizer,
            chunk_size=64,
            overlap=64,
        )


def test_document_embedding_configuration():
    model = Mock()

    model.encode.return_value = np.array(
        [[1.0, 0.0]],
        dtype=np.float64,
    )

    result = embed_documents(model, ["Document content"])

    assert result.dtype == np.float32
    assert result.flags.c_contiguous

    model.encode.assert_called_once_with(
        ["Document content"],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def test_query_instruction_and_validation():
    model = Mock()
    model.max_seq_length = 512
    model.tokenizer.encode.return_value = [1, 2, 3]

    model.encode.return_value = np.array(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    embed_queries(model, ["deployment status"])

    assert model.encode.call_args.args[0] == [QUERY_INSTRUCTION + "deployment status"]

    with pytest.raises(ValueError, match="nonempty"):
        embed_queries(model, [" "])

    model.tokenizer.encode.return_value = [1] * 513

    with pytest.raises(ValueError, match="token limit"):
        embed_queries(model, ["long query"])


def test_index_build(vectors):
    index = build_index(vectors)

    assert index.ntotal == 3
    assert index.d == 3


def test_invalid_embeddings_rejected():
    with pytest.raises(ValueError, match="L2-normalized"):
        build_index(np.array([[2.0, 0.0]], dtype=np.float32))


def test_index_persistence(vectors, metadata, tmp_path):
    index = build_index(vectors)

    save_index(index, metadata, tmp_path)

    restored_index, restored_metadata = load_index(tmp_path)

    pd.testing.assert_frame_equal(
        metadata,
        restored_metadata,
    )

    np.testing.assert_allclose(
        restored_index.reconstruct_n(0, 3),
        vectors,
    )

    with pytest.raises(ValueError, match="row counts"):
        save_index(index, metadata.iloc[:2], tmp_path)


def test_dense_ranking(vectors, metadata):
    index = build_index(vectors)

    results = search_vectors(
        index,
        metadata,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        top_k=100,
    )[0]

    assert results["doc_id"].tolist() == [
        "doc_0",
        "doc_1",
        "doc_2",
    ]

    assert results["rank"].tolist() == [1, 2, 3]

    np.testing.assert_allclose(
        results["score"],
        [1.0, 0.8, 0.0],
        atol=1e-6,
    )


def test_batch_search_and_candidate_limit(vectors, metadata):
    index = build_index(vectors)

    queries = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    results = search_vectors(
        index,
        metadata,
        queries,
        top_k=2,
    )

    assert len(results) == 2
    assert all(len(result) == 2 for result in results)
    assert results[0].iloc[0]["doc_id"] == "doc_0"
    assert results[1].iloc[0]["doc_id"] == "doc_2"

    with pytest.raises(ValueError, match="retrieval depth"):
        search_vectors(index, metadata, queries, top_k=101)

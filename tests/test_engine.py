"""Focused tests for the persistent retrieval engine."""

from unittest.mock import Mock

import pandas as pd
import pytest

from src import engine


@pytest.fixture
def retriever(monkeypatch):
    chunks = pd.DataFrame(
        {
            "chunk_id": ["a::0", "b::0"],
            "doc_id": ["a", "b"],
        }
    )

    config = {
        "embedding": {
            "dimension": 768,
            "revision": "test-revision",
        },
        "indexed_chunks": 2,
        "ordered_chunk_id_sha256": engine._ordered_chunk_hash(chunks),
        "fusion": {
            "smoothing": 60,
            "dense_weight": 1.0,
            "bm25_weight": 9.0,
        },
    }

    validate = Mock(return_value=config)
    dense = Mock(d=768)
    lexical = Mock()
    model = Mock()

    monkeypatch.setattr(engine, "validate_bundle", validate)
    monkeypatch.setattr(
        engine,
        "load_index",
        Mock(return_value=(dense, chunks)),
    )
    monkeypatch.setattr(
        engine,
        "load_bm25_index",
        Mock(return_value=lexical),
    )
    monkeypatch.setattr(
        engine,
        "load_embedding_model",
        Mock(return_value=model),
    )

    return engine.RetrievalEngine()


def test_default_bundle_is_selected_20k():
    assert engine.DEFAULT_BUNDLE.name == "retrieval_20k"


def test_engine_loads_model_once(retriever):
    engine.load_embedding_model.assert_called_once_with(
        revision="test-revision",
        device="cpu",
    )

    assert retriever.chunks_by_id.index.name == "chunk_id"


def test_search_uses_frozen_fusion(retriever, monkeypatch):
    expected = pd.DataFrame({"chunk_id": ["a::0"]})
    search = Mock(return_value=expected)

    monkeypatch.setattr(engine, "hybrid_search", search)

    result = retriever.search("  enterprise query  ", top_k=5)

    assert result is expected

    search.assert_called_once_with(
        retriever.model,
        retriever.dense_index,
        retriever.lexical_index,
        retriever.chunks,
        retriever.chunks_by_id,
        "enterprise query",
        top_k=5,
        smoothing=60,
        dense_weight=1.0,
        bm25_weight=9.0,
    )


@pytest.mark.parametrize("query", ["", "   ", None])
def test_search_rejects_invalid_query(retriever, query):
    with pytest.raises(ValueError, match="Query"):
        retriever.search(query)


@pytest.mark.parametrize("top_k", [0, 101, 2.5])
def test_search_rejects_invalid_depth(retriever, top_k):
    with pytest.raises(ValueError, match="depth"):
        retriever.search("enterprise query", top_k=top_k)


def test_missing_bundle_fails_before_model_loading(tmp_path, monkeypatch):
    model_loader = Mock()

    monkeypatch.setattr(
        engine,
        "load_embedding_model",
        model_loader,
    )

    with pytest.raises(FileNotFoundError):
        engine.RetrievalEngine(tmp_path)

    model_loader.assert_not_called()

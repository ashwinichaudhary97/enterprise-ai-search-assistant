import pandas as pd
import pytest

from src.dataset import (
    id_fingerprint,
    load_corpus,
    validate_corpus,
    validate_nested_corpora,
    validate_question_splits,
)


@pytest.fixture
def corpus():
    return pd.DataFrame(
        {
            "record_id": ["d1", "d2"],
            "doc_id": ["d1", "d2"],
            "source_type": ["jira", "slack"],
            "title": ["Project update", "Team discussion"],
            "content": ["Deployment approved.", "Testing completed."],
        }
    )


def test_valid_corpus(corpus):
    validate_corpus(corpus, expected_size=2)


def test_parquet_loading(corpus, tmp_path):
    path = tmp_path / "corpus.parquet"
    corpus.to_parquet(path, index=False)

    loaded = load_corpus(path, expected_size=2)

    pd.testing.assert_frame_equal(loaded, corpus)


def test_duplicate_record_ids_rejected(corpus):
    corpus.loc[1, "record_id"] = "d1"

    with pytest.raises(ValueError, match="Duplicate internal"):
        validate_corpus(corpus, expected_size=2)


def test_shared_benchmark_id_allowed(corpus):
    corpus["doc_id"] = "d1"
    corpus["record_id"] = ["d1__v1", "d1__v2"]

    validate_corpus(corpus, expected_size=2)


def test_empty_content_rejected(corpus):
    corpus.loc[0, "content"] = " "

    with pytest.raises(ValueError, match="Empty values in content"):
        validate_corpus(corpus, expected_size=2)


def test_wrong_corpus_size_rejected(corpus):
    with pytest.raises(ValueError, match="Unexpected corpus size"):
        validate_corpus(corpus, expected_size=3)


def test_evaluation_annotations_rejected(corpus):
    corpus["gold_answer"] = "Reference answer"

    with pytest.raises(ValueError, match="Unexpected corpus schema"):
        validate_corpus(corpus, expected_size=2)


def test_nested_corpora(corpus):
    validate_nested_corpora(corpus.iloc[:1], corpus)


def test_changed_shared_content_rejected(corpus):
    smaller = corpus.iloc[:1].copy()
    smaller.loc[0, "content"] = "Changed content"

    with pytest.raises(AssertionError):
        validate_nested_corpora(smaller, corpus)


def test_disjoint_question_splits():
    dev = pd.DataFrame({"question_id": ["q1", "q2"]})
    heldout = pd.DataFrame({"question_id": ["q3"]})

    validate_question_splits(dev, heldout)


def test_overlapping_question_splits_rejected():
    dev = pd.DataFrame({"question_id": ["q1", "q2"]})
    heldout = pd.DataFrame({"question_id": ["q2"]})

    with pytest.raises(ValueError, match="Question splits overlap"):
        validate_question_splits(dev, heldout)


def test_identifier_fingerprint():
    assert id_fingerprint(["d1", "d2"]) == id_fingerprint(["d2", "d1"])
    assert id_fingerprint(["d1"]) != id_fingerprint(["d2"])

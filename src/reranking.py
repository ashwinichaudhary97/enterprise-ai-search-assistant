import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder

from src.retrieval import CANDIDATE_K

RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANKER_MAX_LENGTH = 512
RERANKER_BATCH_SIZE = 64


def load_reranker(
    revision: str = RERANKER_REVISION,
    device: str = "cpu",
) -> CrossEncoder:
    """Load the revision-pinned passage relevance model."""
    if not revision.strip():
        raise ValueError("A model revision is required.")

    return CrossEncoder(
        RERANKER_MODEL_ID,
        revision=revision,
        max_length=RERANKER_MAX_LENGTH,
        device=device,
        trust_remote_code=False,
    )


def _validate_candidates(candidates: pd.DataFrame) -> None:
    required = {"chunk_id", "doc_id", "title", "content", "rank"}

    if not required.issubset(candidates.columns):
        raise ValueError("Candidates are missing required columns.")

    if len(candidates) > CANDIDATE_K:
        raise ValueError("Candidate depth exceeds the configured limit.")

    if candidates[list(required)].isna().any().any():
        raise ValueError("Candidate metadata contains missing values.")

    if not candidates["chunk_id"].is_unique:
        raise ValueError("Candidate chunk IDs must be unique.")

    expected_ranks = np.arange(1, len(candidates) + 1)

    if not np.array_equal(
        candidates["rank"].to_numpy(),
        expected_ranks,
    ):
        raise ValueError("Candidates must have consecutive ordered ranks.")


def build_reranker_pairs(
    query: str,
    candidates: pd.DataFrame,
) -> list[tuple[str, str]]:
    """Construct query-passage inputs from original evidence text."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    _validate_candidates(candidates)

    passages = candidates["title"] + "\n\n" + candidates["content"]

    return [(query, passage) for passage in passages]


def score_pairs(
    model: CrossEncoder,
    pairs: list[tuple[str, str]],
    batch_size: int = RERANKER_BATCH_SIZE,
    show_progress: bool = False,
) -> np.ndarray:
    """Score query-passage pairs using cross-encoder inference."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if not pairs:
        return np.empty(0, dtype=np.float32)

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=show_progress,
        ),
        dtype=np.float32,
    )

    if scores.shape != (len(pairs),):
        raise ValueError("Expected one relevance score per input pair.")

    if not np.isfinite(scores).all():
        raise ValueError("Reranker returned non-finite scores.")

    return scores


def rank_by_scores(
    candidates: pd.DataFrame,
    scores: np.ndarray,
) -> pd.DataFrame:
    """Reorder candidates without changing the candidate set."""
    _validate_candidates(candidates)

    scores = np.asarray(scores, dtype=np.float32)

    if scores.shape != (len(candidates),):
        raise ValueError("Score count must match candidate count.")

    if not np.isfinite(scores).all():
        raise ValueError("Relevance scores must be finite.")

    result = candidates.copy()

    result["retrieval_rank"] = result["rank"]

    if "score" in result.columns:
        result["retrieval_score"] = result["score"]

    result["score"] = scores

    result = result.sort_values(
        ["score", "retrieval_rank"],
        ascending=[False, True],
    ).reset_index(drop=True)

    result["rank"] = np.arange(1, len(result) + 1)

    return result


def rerank_candidates(
    model: CrossEncoder,
    query: str,
    candidates: pd.DataFrame,
    batch_size: int = RERANKER_BATCH_SIZE,
) -> pd.DataFrame:
    """Score and reorder the existing retrieval candidates."""
    pairs = build_reranker_pairs(query, candidates)
    scores = score_pairs(model, pairs, batch_size=batch_size)

    return rank_by_scores(candidates, scores)

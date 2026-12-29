"""BGE embedding generation for enterprise retrieval."""

import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunking import MAX_INPUT_TOKENS, MODEL_ID

EMBEDDING_DIMENSION = 768
DEFAULT_BATCH_SIZE = 32

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def load_embedding_model(revision, device="cpu"):
    """Load a reproducible embedding model and its tokenizer."""
    if not revision:
        raise ValueError("An explicit model revision is required.")

    model = SentenceTransformer(
        MODEL_ID,
        revision=revision,
        device=device,
        trust_remote_code=False,
    )

    if model.get_sentence_embedding_dimension() != EMBEDDING_DIMENSION:
        raise ValueError("Unexpected embedding dimension.")

    if model.max_seq_length != MAX_INPUT_TOKENS:
        raise ValueError("Unexpected model sequence length.")

    return model


def embed_documents(
    model,
    texts,
    batch_size=DEFAULT_BATCH_SIZE,
    show_progress=False,
):
    """Encode title-enriched document chunks."""
    texts = list(texts)

    if not texts:
        raise ValueError("No document texts supplied.")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )

    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_queries(
    model,
    queries,
    batch_size=DEFAULT_BATCH_SIZE,
):
    """Encode queries using the BGE retrieval instruction."""
    queries = list(queries)

    if not queries or any(not query.strip() for query in queries):
        raise ValueError("Queries must be nonempty.")

    texts = [QUERY_INSTRUCTION + query.strip() for query in queries]

    for text in texts:
        token_count = len(
            model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )
        )

        if token_count > model.max_seq_length:
            raise ValueError("Query exceeds the embedding token limit.")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return np.ascontiguousarray(vectors, dtype=np.float32)

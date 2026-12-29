"""Token-aware document chunking for enterprise retrieval."""

import pandas as pd

MODEL_ID = "BAAI/bge-base-en-v1.5"
MAX_INPUT_TOKENS = 512
CHUNK_SIZE = 384
CHUNK_OVERLAP = 64
MAX_TITLE_TOKENS = 96


def chunk_document(
    document,
    tokenizer,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Split a document into overlapping token-aware text windows."""
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required.")

    if not 0 <= overlap < chunk_size <= CHUNK_SIZE:
        raise ValueError("Invalid chunk size or overlap.")

    title = document["title"]
    content = document["content"]

    title_ids = tokenizer.encode(
        title,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_TITLE_TOKENS,
    )

    embedding_title = tokenizer.decode(
        title_ids,
        skip_special_tokens=True,
    )

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    title_tokens = len(
        tokenizer.encode(
            embedding_title,
            add_special_tokens=False,
        )
    )

    content_budget = min(
        chunk_size,
        MAX_INPUT_TOKENS - title_tokens - special_tokens - 4,
    )

    if content_budget <= overlap:
        raise ValueError("Insufficient content token budget.")

    windows = tokenizer(
        content,
        add_special_tokens=False,
        truncation=True,
        max_length=content_budget,
        stride=overlap,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )

    chunks = []

    for position, offsets in enumerate(windows["offset_mapping"]):
        if not offsets:
            continue

        start = offsets[0][0]
        end = offsets[-1][1]

        if position == 0:
            start = 0

        if position == len(windows["offset_mapping"]) - 1:
            end = len(content)

        text = content[start:end]
        embedding_text = f"{embedding_title}\n\n{text}"

        token_count = len(
            tokenizer.encode(
                embedding_text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )
        )

        if token_count > MAX_INPUT_TOKENS:
            raise ValueError(f"Embedding token limit exceeded: {document['record_id']}:{position}")

        chunks.append(
            {
                "chunk_id": f"{document['record_id']}::{position}",
                "record_id": document["record_id"],
                "doc_id": document["doc_id"],
                "source_type": document["source_type"],
                "title": title,
                "chunk_index": position,
                "char_start": start,
                "char_end": end,
                "content": text,
                "embedding_text": embedding_text,
                "token_count": token_count,
            }
        )

    if not chunks:
        raise ValueError(f"No chunks generated for {document['record_id']}")

    return chunks


def chunk_corpus(
    corpus,
    tokenizer,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Convert prepared document records into searchable chunks."""
    chunks = []

    for document in corpus.to_dict(orient="records"):
        chunks.extend(
            chunk_document(
                document,
                tokenizer,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    result = pd.DataFrame(chunks)

    if not result["chunk_id"].is_unique:
        raise ValueError("Duplicate chunk identifiers.")

    return result

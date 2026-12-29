"""Recursive and source-aware chunking with original-text traceability."""

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.chunking import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_INPUT_TOKENS,
    MAX_TITLE_TOKENS,
    chunk_document,
)

STRATEGIES = ("recursive", "source_aware")

# Match physical or serialized newline boundaries without decoding content.
NEWLINE = r"(?:\r?\n|\\r\\n|\\n)"
PARAGRAPH = rf"(?:{NEWLINE}[ \t]*){{2,}}"

GENERIC_SEPARATORS = [
    PARAGRAPH,
    NEWLINE,
    r"[ \t]+",
    "",
]

HEADING = rf"{NEWLINE}[ \t]*#{{1,6}}[ \t]+"

SOURCE_SEPARATORS = {
    "slack": [
        rf"{NEWLINE}[ \t]*[A-Za-z][\w .'-]{{1,40}}:[ \t]+",
    ],
    "gmail": [
        r'"\s*,\s*"',
        rf"{NEWLINE}[ \t]*(?:From|Subject):[ \t]*",
    ],
    "fireflies": [
        rf"{NEWLINE}[ \t]*\[?\d{{1,2}}:\d{{2}}"
        r"(?::\d{2})?\]?[ \t]*",
        rf"{NEWLINE}[ \t]*[A-Za-z][\w .'-]{{1,40}}:[ \t]+",
    ],
    "confluence": [
        HEADING,
        rf"{NEWLINE}[ \t]*[=-]{{3,}}[ \t]*{NEWLINE}",
    ],
    "github": [
        HEADING,
        rf"{NEWLINE}[ \t]*(?:Description|Body|Comment):",
    ],
    "google_drive": [
        HEADING,
    ],
    "hubspot": [
        rf"{NEWLINE}[ \t]*(?:Notes?|Activity|Description|"
        r"Contact|Company|Deal):",
    ],
    "jira": [
        HEADING,
        rf"{NEWLINE}[ \t]*(?:Description|Impact|"
        r"Steps to Reproduce|Expected Behavior|"
        r"Actual Behavior|Comments?):",
    ],
    "linear": [
        HEADING,
        rf"{NEWLINE}[ \t]*(?:Description|Timeline|"
        r"Investigation|Action Items?|Comments?):",
    ],
}


def _token_length(tokenizer, text):
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
    )


def _embedding_title(title, tokenizer):
    title_ids = tokenizer.encode(
        title,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_TITLE_TOKENS,
    )

    return tokenizer.decode(
        title_ids,
        skip_special_tokens=True,
    )


def _recover_spans(content, pieces):
    """Recover monotonic, gap-free spans from unchanged text pieces."""
    spans = []

    for piece in pieces:
        if not piece:
            continue

        if not spans:
            if not content.startswith(piece):
                return None

            start = 0
        else:
            previous_start, previous_end = spans[-1]

            # A new chunk must advance both its start and end.
            minimum_start = max(
                previous_start + 1,
                previous_end - len(piece) + 1,
            )

            start = content.find(
                piece,
                minimum_start,
            )

            if start < 0 or start > previous_end:
                return None

        end = start + len(piece)

        if spans and end <= spans[-1][1]:
            return None

        spans.append((start, end))

    if not spans or spans[-1][1] != len(content):
        return None

    return spans


def _source_separators(source_type, content):
    """Return conservative structural preferences for a source."""
    separators = SOURCE_SEPARATORS.get(
        source_type,
        [],
    )

    # Avoid interpreting code lines as speaker labels in fenced
    # Slack documents. Generic splitting remains available.
    if source_type == "slack" and "```" in content:
        return []

    return separators


def _validate_chunks(chunks, content, tokenizer, content_budget):
    """Validate original-text coverage and actual model input limits."""
    if not chunks:
        return False

    if chunks[0]["char_start"] != 0:
        return False

    if chunks[-1]["char_end"] != len(content):
        return False

    previous_start = -1
    previous_end = 0

    for chunk in chunks:
        start = chunk["char_start"]
        end = chunk["char_end"]

        if not 0 <= start < end <= len(content):
            return False

        if start <= previous_start or start > previous_end:
            return False

        if end <= previous_end:
            return False

        if chunk["content"] != content[start:end]:
            return False

        if _token_length(tokenizer, chunk["content"]) > content_budget:
            return False

        if chunk["token_count"] > MAX_INPUT_TOKENS:
            return False

        previous_start = start
        previous_end = end

    return True


def chunk_structured_document(
    document,
    tokenizer,
    strategy="recursive",
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Split one document while preserving original evidence offsets."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required.")

    if not 0 <= overlap < chunk_size <= CHUNK_SIZE:
        raise ValueError("Invalid chunk size or overlap.")

    content = document["content"]

    if not content.strip():
        raise ValueError("Document content must be nonempty.")

    embedding_title = _embedding_title(
        document["title"],
        tokenizer,
    )

    title_tokens = _token_length(
        tokenizer,
        embedding_title,
    )

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    content_budget = min(
        chunk_size,
        MAX_INPUT_TOKENS - title_tokens - special_tokens - 4,
    )

    if content_budget <= overlap:
        raise ValueError("Insufficient content token budget.")

    separators = list(GENERIC_SEPARATORS)

    if strategy == "source_aware":
        separators = (
            _source_separators(
                document["source_type"],
                content,
            )
            + separators
        )

    if _token_length(tokenizer, content) <= content_budget:
        spans = [(0, len(content))]
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=content_budget,
            chunk_overlap=overlap,
            length_function=lambda text: _token_length(tokenizer, text),
            separators=separators,
            is_separator_regex=True,
            keep_separator="start",
            strip_whitespace=False,
        )

        pieces = splitter.split_text(content)

        spans = _recover_spans(
            content,
            pieces,
        )

    chunks = []

    if spans is not None:
        for position, (start, end) in enumerate(spans):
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

            chunks.append(
                {
                    "chunk_id": f"{document['record_id']}::{position}",
                    "record_id": document["record_id"],
                    "doc_id": document["doc_id"],
                    "source_type": document["source_type"],
                    "title": document["title"],
                    "chunk_index": position,
                    "char_start": start,
                    "char_end": end,
                    "content": text,
                    "embedding_text": embedding_text,
                    "token_count": token_count,
                }
            )

    fallback_reason = None

    if spans is None:
        fallback_reason = "offset_alignment"
    elif not _validate_chunks(
        chunks,
        content,
        tokenizer,
        content_budget,
    ):
        fallback_reason = "coverage_or_token_budget"

    if fallback_reason is not None:
        chunks = chunk_document(
            document,
            tokenizer,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        if not _validate_chunks(
            chunks,
            content,
            tokenizer,
            content_budget,
        ):
            raise ValueError(f"Fallback chunk validation failed for {document['record_id']}")

    for chunk in chunks:
        chunk["chunking_strategy"] = strategy
        chunk["effective_strategy"] = "fixed" if fallback_reason is not None else strategy
        chunk["fallback_reason"] = fallback_reason

    return chunks


def chunk_structured_corpus(
    corpus,
    tokenizer,
    strategy="recursive",
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP,
):
    """Convert prepared records into alternative searchable chunks."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    if corpus.empty:
        raise ValueError("Corpus must be nonempty.")

    chunks = []

    for document in corpus.to_dict(orient="records"):
        chunks.extend(
            chunk_structured_document(
                document,
                tokenizer,
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    result = pd.DataFrame(chunks)

    if not result["chunk_id"].is_unique:
        raise ValueError("Duplicate chunk identifiers.")

    return result

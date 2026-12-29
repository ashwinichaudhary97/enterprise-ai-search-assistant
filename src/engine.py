"""Load and query a verified persistent retrieval bundle."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.chunking import MODEL_ID
from src.embeddings import (
    EMBEDDING_DIMENSION,
    QUERY_INSTRUCTION,
    load_embedding_model,
)
from src.hybrid import hybrid_search
from src.indexing import load_index
from src.lexical import load_bm25_index
from src.retrieval import CANDIDATE_K

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BUNDLE = PROJECT_ROOT / "artifacts" / "retrieval" / "retrieval_20k"

FREEZE_PATH = PROJECT_ROOT / "evaluation" / "frozen_retrieval_config.json"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def _ordered_chunk_hash(chunks: pd.DataFrame) -> str:
    payload = json.dumps(
        chunks["chunk_id"].tolist(),
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_bundle(bundle_dir: Path) -> dict:
    """Validate trusted local artifacts against the committed freeze."""
    bundle_dir = Path(bundle_dir)

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))

    freeze_bytes = FREEZE_PATH.read_bytes().replace(b"\r\n", b"\n")
    freeze = json.loads(freeze_bytes)

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported bundle schema.")

    if manifest["freeze_manifest_sha256"] != hashlib.sha256(freeze_bytes).hexdigest():
        raise ValueError("Bundle configuration freeze mismatch.")

    name = manifest["configuration_name"]
    config = freeze["configurations"].get(name)

    if config is None or config != manifest["frozen_configuration"]:
        raise ValueError("Unknown or modified frozen configuration.")

    if config["role"] != "final" or config["reranking_depth"] != 0:
        raise ValueError("Unsupported retrieval configuration.")

    if (
        config["dense_retrieval"]["candidate_k"] != CANDIDATE_K
        or config["lexical_retrieval"]["candidate_k"] != CANDIDATE_K
        or config["final_candidate_k"] != CANDIDATE_K
    ):
        raise ValueError("Candidate depth mismatch.")

    embedding = config["embedding"]

    if (
        embedding["model_id"] != MODEL_ID
        or embedding["dimension"] != EMBEDDING_DIMENSION
        or embedding["query_instruction"] != QUERY_INSTRUCTION
        or not embedding["normalize_embeddings"]
    ):
        raise ValueError("Unsupported embedding configuration.")

    if manifest["dense_directory"] != "dense" or manifest["bm25_directory"] != "bm25":
        raise ValueError("Unexpected bundle layout.")

    expected = {}

    for item in config["artifact_files"]:
        directory, filename = item["relative_path"].split("/", 1)

        if directory == config["dense_retrieval"]["directory"]:
            relative = f"dense/{filename}"
        elif directory == config["lexical_retrieval"]["directory"]:
            relative = f"bm25/{filename}"
        else:
            raise ValueError("Unexpected frozen artifact directory.")

        expected[relative] = (
            item["size_bytes"],
            item["sha256"],
        )

    actual = {
        item["relative_path"]: (
            item["size_bytes"],
            item["sha256"],
        )
        for item in manifest["artifact_files"]
    }

    if actual != expected or len(manifest["artifact_files"]) != len(expected):
        raise ValueError("Bundle artifact identities mismatch.")

    for relative, (size, checksum) in expected.items():
        path = bundle_dir / relative

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size != size or _file_sha256(path) != checksum:
            raise ValueError(f"Artifact integrity failure: {relative}")

    return config


class RetrievalEngine:
    """Reusable hybrid retriever with persistent indexes."""

    def __init__(
        self,
        bundle_dir: Path = DEFAULT_BUNDLE,
        device: str = "cpu",
    ):
        bundle_dir = Path(bundle_dir)

        self.config = validate_bundle(bundle_dir)

        self.dense_index, self.chunks = load_index(bundle_dir / "dense")

        if (
            self.dense_index.d != self.config["embedding"]["dimension"]
            or len(self.chunks) != self.config["indexed_chunks"]
        ):
            raise ValueError("Dense index configuration mismatch.")

        if _ordered_chunk_hash(self.chunks) != self.config["ordered_chunk_id_sha256"]:
            raise ValueError("Chunk metadata ordering mismatch.")

        self.lexical_index = load_bm25_index(
            bundle_dir / "bm25",
            self.chunks,
        )

        self.chunks_by_id = self.chunks.set_index("chunk_id")

        self.model = load_embedding_model(
            revision=self.config["embedding"]["revision"],
            device=device,
        )

    def search(
        self,
        query: str,
        top_k: int = CANDIDATE_K,
    ) -> pd.DataFrame:
        """Return ranked chunks while preserving fixed candidate depth."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be nonempty text.")

        if not isinstance(top_k, int) or not 1 <= top_k <= CANDIDATE_K:
            raise ValueError("Invalid output depth.")

        fusion = self.config["fusion"]

        return hybrid_search(
            self.model,
            self.dense_index,
            self.lexical_index,
            self.chunks,
            self.chunks_by_id,
            query.strip(),
            top_k=top_k,
            smoothing=fusion["smoothing"],
            dense_weight=fusion["dense_weight"],
            bm25_weight=fusion["bm25_weight"],
        )

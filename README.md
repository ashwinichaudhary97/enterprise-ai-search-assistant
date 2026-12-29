# Enterprise AI Search Assistant

A benchmark-driven enterprise retrieval-augmented generation project
using EnterpriseRAG-Bench.

## Dataset

The project uses two reproducible, nested enterprise document corpora
containing 10,000 and 20,000 records across nine source types.

All 722 annotated supporting document IDs are preserved in both corpora.

The 500 benchmark questions are divided into stratified development
and held-out sets of 350 and 150 questions respectively.

## Documentation

- [Dataset preparation](notebooks/01_dataset_preparation.ipynb)
- [Evaluation methodology](docs/EVALUATION.md)
- [Engineering failure log](docs/FAILURE_LOG.md)
- [Dataset manifest](evaluation/dataset_manifest.json)

## Development setup

Requires Python 3.11 and uv.

    uv sync --locked
    uv run python -m pytest
    uv run ruff check .

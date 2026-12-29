# Evaluation methodology

## Dataset

The project uses [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)
at revision `69916e31c68aa5963c00248fd7f0bc12d04fd235`.

The original dataset contains 511,962 document rows and 500 benchmark
questions spanning nine enterprise sources and ten question categories.

## Corpus construction

Two nested corpora were constructed using evidence-preserving,
source-stratified sampling with random seed 42.

All 722 annotated evidence IDs are represented in both corpora.
One evidence ID maps to two distinct source records, resulting in
723 preserved evidence records.

Additional records were sampled proportionally to the available
non-evidence source distribution.

| Measurement | 10K corpus | 20K corpus |
|---|---:|---:|
| Document records | 10,000 | 20,000 |
| Unique benchmark IDs | 9,999 | 19,999 |
| Evidence records | 723 | 723 |
| Additional records | 9,277 | 19,277 |
| Blank content | 0 | 0 |
| Blank titles | 0 | 0 |
| Parquet size (MiB) | 27.84 | 55.08 |

The 10K corpus is a strict subset of the 20K corpus.
Shared records have identical content and metadata.

## Question splits

Questions were stratified by question type using a 70/30 split
and random seed 42.

| Split | Questions | Retrieval eligible | No annotated evidence |
|---|---:|---:|---:|
| Development | 350 | 329 | 21 |
| Held-out | 150 | 141 | 9 |
| Total | 500 | 470 | 30 |

Question text, reference answers and relevance annotations are stored
separately from the searchable document corpus.

## Evaluation limitations

- Corpus construction uses relevance annotations from all benchmark
  questions to preserve supporting evidence. These are benchmark-conditioned
  subsets, not independent random samples of the full corpus.
- The held-out split supports unseen-query evaluation, but does not establish
  unseen-document generalization.
- Results on these subsets are not directly comparable with full-corpus
  EnterpriseRAG-Bench leaderboard results.
- Additional sampled documents are not necessarily irrelevant; benchmark
  relevance annotations may be incomplete.
- Questions without annotated evidence are excluded from document-level
  retrieval metrics.
- High-level synthesis and information-not-found questions must be interpreted
  relative to the available subset rather than the complete enterprise corpus.
- One annotated document ID represents two distinct records. Document-level
  relevance annotations cannot distinguish between these variants.

## Reproducibility

The dataset revision, sampling seed, corpus identifiers, question split
fingerprints and library versions are recorded in
[dataset_manifest.json](../evaluation/dataset_manifest.json).

The preparation implementation is available in
[01_dataset_preparation.ipynb](../notebooks/01_dataset_preparation.ipynb).

Corpus construction completed in 70.00 seconds on Kaggle.
Saved artifact validation completed in 2.01 seconds.

## Dense retrieval baseline

The initial retrieval implementation uses reusable Python modules
for document chunking, embedding generation, persistent vector
indexing, and ranked search.

| Parameter | Configuration |
|---|---|
| Embedding model | BAAI/bge-base-en-v1.5 |
| Model revision | a5beb1e3e68b9ab74eb54cfd186867f64f240e1a |
| Embedding dimension | 768 |
| Maximum input length | 512 tokens |
| Baseline chunk size | 384 content tokens |
| Chunk overlap | 64 tokens |
| Maximum title budget | 96 tokens |
| Embedding normalization | L2 |
| Vector index | FAISS IndexFlatIP |
| Candidate depth | 100 |
| Evaluation cutoffs | 5, 10, 20, 50, 100 |

The chunking implementation preserves original document text using
tokenizer character offsets. Chunk identifiers derive from unique
record identifiers, while original benchmark document identifiers
are retained for document-level relevance evaluation.

Document titles are included in embedding inputs within the model
token budget. Search queries use the BGE retrieval instruction.

Normalized float32 embeddings are indexed using exact inner-product
search, equivalent to cosine similarity for normalized vectors.

FAISS indexes and chunk metadata are persisted separately using
native FAISS serialization and Parquet.

The configuration is recorded in
[retrieval_config.json](../evaluation/retrieval_config.json).

### Implementation verification

The local test suite passed 24 tests, including 12 dataset tests
and 12 retrieval tests, in 17.99 seconds.

Retrieval tests cover actual tokenizer behavior, chunk identity,
token limits, embedding configuration, synthetic-vector ranking,
and index persistence.

These checks establish implementation correctness for the tested
cases. They do not constitute benchmark retrieval results or
verification of full-model inference.

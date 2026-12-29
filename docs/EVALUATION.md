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

## Baseline construction: 10K corpus

The fixed-size dense baseline was constructed on Kaggle using one
Tesla T4 GPU, with batch size 32 and float32 normalized embeddings.

| Measurement | Result |
| --- | ---: |
| Document records | 10,000 |
| Unique benchmark document IDs | 9,999 |
| Generated chunks | 45,262 |
| Mean chunks per document | 4.53 |
| Single-chunk documents | 222 |
| Multi-chunk documents | 9,778 |
| Mean embedding input tokens | 360.82 |
| Median embedding input tokens | 394 |
| P95 embedding input tokens | 407 |
| Maximum embedding input tokens | 482 |
| Total embedding input tokens | 16,331,488 |
| Chunking time | 88.63 s |
| Embedding generation time | 1,072.73 s |
| Embedding throughput | 42.19 chunks/s |
| Peak allocated GPU memory | 0.98 GiB |
| Peak reserved GPU memory | 1.30 GiB |
| FAISS construction time | 0.19 s |
| Artifact save time | 0.57 s |
| Artifact reload time | 0.53 s |
| Total measured construction time | 1,162.12 s |
| FAISS index size | 132.60 MiB |
| Chunk metadata size | 29.94 MiB |
| Combined artifact size | 162.55 MiB |

Construction time includes chunking, embedding generation, index
construction and artifact persistence. It excludes environment setup,
model loading, artifact reload and subsequent evaluation.

All document records were represented in the generated chunks.
Character-offset coverage, unique chunk identifiers, embedding input
limits, vector normalization and persisted metadata alignment passed
verification.

The construction environment used PyTorch 2.11.0+cu130,
Transformers 4.57.6, Sentence Transformers 5.7.0,
Hugging Face Hub 0.36.2, FAISS CPU 1.16.1 and NumPy 2.1.3.
The local CPU environment uses a separate PyTorch build.

The index was constructed using repository commit
`9bd92749306c0e4a904c37e2f3920abde29d98fb`.

## Retrieval evaluation methodology

Retrieval evaluation uses ir-measures 0.4.3 with binary document-level
relevance judgments from the benchmark's expected_doc_ids annotations.

- Retrieve at most 100 ranked chunks per question.
- Deduplicate original document IDs while preserving first occurrence.
- Do not retrieve additional chunks to fill the document ranking.
- Evaluate Recall, Precision, Hit Rate, MRR and nDCG at 5, 10, 20, 50
  and 100.
- Precision uses the requested cutoff as its denominator, even when
  fewer unique documents are retrieved.
- Aggregate metrics are macro-averaged across eligible questions.
- Questions without annotated evidence are excluded from retrieval
  metrics, not treated as negative relevance judgments.
- Report category-level metrics and retain per-query results.
- Measure sequential retrieval-call latency, including query embedding,
  search and ranked metadata retrieval.
- Model initialization and index loading are measured separately.

The evaluation implementation passed 10 additional correctness and
integration tests, bringing the local test suite to 34 passing tests.

## Dense baseline retrieval results: 10K development corpus

The fixed-token dense baseline was evaluated on 329 eligible
development questions. Twenty-one questions without annotated
document evidence were excluded from retrieval metrics.

| Cutoff | Recall | Precision | Hit Rate | MRR | nDCG |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.7223 | 0.2061 | 0.7660 | 0.6901 | 0.6832 |
| 10 | 0.7976 | 0.1179 | 0.8298 | 0.6987 | 0.7059 |
| 20 | 0.8226 | 0.0619 | 0.8480 | 0.7000 | 0.7135 |
| 50 | 0.8764 | 0.0265 | 0.8936 | 0.7016 | 0.7256 |
| 100 | 0.8894 | 0.0134 | 0.9058 | 0.7018 | 0.7279 |

### Category-level performance

| Question category | Questions | Recall@5 | Recall@10 | Recall@100 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| semantic | 88 | 0.4545 | 0.5455 | 0.7273 | 0.4052 |
| completeness | 14 | 0.4579 | 0.5639 | 0.6901 | 0.5554 |
| project_related | 28 | 0.7045 | 0.8399 | 0.9264 | 0.8067 |
| conflicting_info | 14 | 0.8571 | 0.8571 | 0.9286 | 0.8514 |
| basic | 122 | 0.8115 | 0.8852 | 0.9590 | 0.7815 |
| constrained | 21 | 0.9762 | 1.0000 | 1.0000 | 0.9767 |
| miscellaneous | 14 | 1.0000 | 1.0000 | 1.0000 | 0.9736 |
| intra_document_reasoning | 28 | 0.9286 | 1.0000 | 1.0000 | 0.8859 |

### Retrieval latency and candidate coverage

| Measurement | Result |
| --- | ---: |
| Mean retrieval latency | 30.28 ms |
| P50 retrieval latency | 29.79 ms |
| P95 retrieval latency | 34.50 ms |
| Mean retrieved chunks | 100.00 |
| Mean unique documents | 65.89 |
| Evaluation time | 10.25 s |

Latency was measured using sequential queries on Kaggle with
GPU-assisted query embeddings and CPU FAISS search.
Three warm-up queries were excluded. Measurements include
minor synchronization and progress-reporting overhead.
These are not CPU deployment or end-to-end generation latencies.

### Evidence coverage and observed limitations

| Candidate evidence coverage | Questions |
| --- | ---: |
| No annotated evidence | 31 |
| Partial annotated evidence | 14 |
| All annotated evidence | 284 |

43 questions had additional annotated evidence
beyond the first ten unique ranked documents.
The Recall@100 minus Recall@10 gap was 9.18
percentage points.

Semantic and completeness questions had the lowest Recall@10.
The results indicate both candidate-generation and ranking
limitations. They do not establish the root cause of either.

The mean unique document count indicates repeated document
IDs within the fixed chunk candidate pool. These additional
chunks may contain complementary evidence.

The results are development-set, document-level measurements
on a benchmark-conditioned subset, not official full-corpus
benchmark scores or held-out answer accuracy.

### Reproducibility

- Construction commit: `9bd92749306c0e4a904c37e2f3920abde29d98fb`
- Evaluation commit: `a6410ee0f43e8b961ad09f25f69ba6cb92d5c81a`
- [Aggregate metrics](../evaluation/results/baseline_dense_fixed_10k/aggregate_metrics.json)
- [Category metrics](../evaluation/results/baseline_dense_fixed_10k/category_metrics.csv)
- [Construction manifest](../evaluation/results/baseline_dense_fixed_10k/baseline_manifest.json)

## Dense baseline corpus scaling: 10K versus 20K

Both nested corpora were evaluated using the same 329 eligible
development questions, pinned embedding model, fixed-token
chunking configuration, exact FAISS search and candidate depth
of 100 chunks.

**Recall@5 is the primary retrieval optimization metric.**
Other retrieval metrics are diagnostic measures used to
investigate candidate coverage and ranking quality.

### Retrieval quality

| Metric | 10K | 20K | Change (pp) |
|---|---:|---:|---:|
| **Recall@5** | 72.23% | 68.76% | -3.47 |
| recall@10 | 79.76% | 74.20% | -5.56 |
| recall@20 | 82.26% | 79.72% | -2.54 |
| recall@50 | 87.64% | 83.82% | -3.82 |
| recall@100 | 88.94% | 86.70% | -2.23 |
| precision@5 | 20.61% | 19.27% | -1.34 |
| hit_rate@5 | 76.60% | 73.56% | -3.04 |
| mrr@5 | 69.01% | 64.88% | -4.13 |
| ndcg@5 | 68.32% | 63.92% | -4.40 |

### Category-level Recall@5

| Category | Questions | 10K | 20K | Change (pp) |
|---|---:|---:|---:|---:|
| basic | 122 | 81.15% | 79.51% | -1.64 |
| completeness | 14 | 45.79% | 39.29% | -6.50 |
| conflicting_info | 14 | 85.71% | 85.71% | +0.00 |
| constrained | 21 | 97.62% | 97.62% | +0.00 |
| intra_document_reasoning | 28 | 92.86% | 89.29% | -3.57 |
| miscellaneous | 14 | 100.00% | 100.00% | +0.00 |
| project_related | 28 | 70.45% | 65.09% | -5.36 |
| semantic | 88 | 45.45% | 38.64% | -6.82 |

### Candidate coverage diagnostics

| Diagnostic | 10K | 20K |
|---|---:|---:|
| Recall@100 minus Recall@5 | 16.71 pp | 17.94 pp |
| Questions with evidence beyond top five | 73 | 77 |
| Questions missing some candidate evidence | 45 | 54 |
| Questions with no candidate evidence | 31 | 37 |

### Resource scaling

| Metric | 10K | 20K |
|---|---:|---:|
| Document records | 10,000 | 20,000 |
| Indexed chunks | 45,262 | 89,957 |
| Mean retrieval latency (ms) | 30.28 | 43.14 |
| P50 retrieval latency (ms) | 29.79 | 42.60 |
| P95 retrieval latency (ms) | 34.50 | 47.01 |
| Mean unique retrieved documents | 65.89 | 69.14 |
| FAISS index (MiB) | 132.60 | 263.55 |
| Chunk metadata (MiB) | 29.94 | 59.23 |
| Total artifact size (MiB) | 162.55 | 322.78 |

The 20K index reused 45,262 existing float32 vectors and
generated 44,695 additional vectors. Approximately 50.32%
of the combined embedding workload was reused.

Incremental construction required 1,156.13 seconds,
including 1,058.12 seconds of additional embedding computation.
This is not an independently measured full 20K rebuild time.

### Interpretation

- Recall@5 declined by 3.47 percentage points on the larger corpus.
- Across paired questions, 309 were unchanged, 20 declined,
  and none improved.
- Both corpora contain the same annotated evidence IDs.
  Additional records introduce competing retrieval candidates.
  This is consistent with the observed decline, although
  incomplete relevance annotations limit causal interpretation.
- Semantic and completeness questions remain the weakest categories.
- Candidate coverage indicates potential for complementary lexical
  retrieval and reranking, but does not guarantee improvement.
- The observed scaling decline is not an implementation failure.

### Configuration-selection policy

The development quality objective is Recall@5 greater than 83%.
Prefer the 20K corpus if it exceeds this threshold and deployment
is feasible. Otherwise, prefer a qualifying 10K configuration.
If neither qualifies after justified optimization, report the
best measured configuration and the unmet target honestly.

Share computation across nested corpora wherever possible.
Freeze the selected configuration before held-out evaluation.
Held-out results must not determine configuration selection.

### Reproducibility and limitations

These are benchmark-conditioned nested subsets, not independent
random samples or official full-corpus benchmark results.
Latency was measured in the Kaggle retrieval environment, not
as deployed application or end-to-end generation latency.

Measured artifacts:

- [10K baseline results](../evaluation/results/baseline_dense_fixed_10k/)
- [20K baseline results](../evaluation/results/baseline_dense_fixed_20k/)

## BM25 lexical retrieval

BM25S 0.3.18 provides sparse lexical indexing, ranked retrieval
and native index persistence over the existing chunk metadata.

| Parameter | Configuration |
|---|---|
| Library | BM25S 0.3.18 |
| Scoring method | Lucene BM25 |
| k1 | 1.5 |
| b | 0.75 |
| Searchable text | Document title and chunk content |
| Tokenization | BM25S lowercase tokenization |
| Stopword removal | Disabled |
| Stemming | Disabled |
| Candidate depth | 100 |
| Zero-score candidates | Excluded |
| Primary metric | Recall@5 |

The lexical retriever returns the same chunk metadata, score
and rank fields as the dense retriever.

Tokenization can be shared across nested corpora, while separate
BM25 indexes retain corpus-specific term and length statistics.

The initial configuration is not tuned. Its retrieval quality
will be measured against the existing dense baselines using
the same eligible development questions.

Nine additional application-specific tests passed, bringing
the local suite to 43 passing tests in 29.94 seconds.

Index-count validation alone does not establish metadata ordering.
Index construction and artifact verification must preserve the
original chunk ordering.

## BM25 development benchmark results

Both lexical indexes were evaluated using the same fixed-token
chunks and 329 eligible development questions as the dense
baselines. Candidate depth remained fixed at 100.

### Retrieval quality

| Metric | Dense 10K | BM25 10K | Dense 20K | BM25 20K |
|---|---:|---:|---:|---:|
| **Recall@5** | 72.23% | 86.48% | 68.76% | 83.08% |
| recall@10 | 79.76% | 91.02% | 74.20% | 88.74% |
| recall@20 | 82.26% | 94.36% | 79.72% | 91.86% |
| recall@50 | 87.64% | 96.21% | 83.82% | 94.25% |
| recall@100 | 88.94% | 96.73% | 86.70% | 96.11% |
| precision@5 | 20.61% | 24.44% | 19.27% | 23.59% |
| hit_rate@5 | 76.60% | 90.27% | 73.56% | 87.23% |
| mrr@5 | 69.01% | 82.82% | 64.88% | 79.29% |
| ndcg@5 | 68.32% | 82.51% | 63.92% | 78.74% |

### Category-level Recall@5

| Category | Questions | BM25 10K | BM25 20K |
|---|---:|---:|---:|
| basic | 122 | 94.26% | 93.44% |
| completeness | 14 | 57.82% | 57.82% |
| conflicting_info | 14 | 96.43% | 92.86% |
| constrained | 21 | 97.62% | 97.62% |
| intra_document_reasoning | 28 | 100.00% | 100.00% |
| miscellaneous | 14 | 100.00% | 92.86% |
| project_related | 28 | 80.12% | 77.64% |
| semantic | 88 | 71.59% | 62.50% |

### Resource comparison

| Measurement | Dense 10K | BM25 10K | Dense 20K | BM25 20K |
|---|---:|---:|---:|---:|
| Mean latency (ms) | 30.28 | 4.01 | 43.14 | 4.90 |
| P50 latency (ms) | 29.79 | 3.95 | 42.60 | 4.78 |
| P95 latency (ms) | 34.50 | 4.86 | 47.01 | 6.33 |
| Search index size (MiB) | 132.60 | 50.55 | 263.55 | 96.60 |

Search index sizes exclude shared chunk metadata.
Latency measurements are indicative: lexical evaluation
includes rank capture, while dense evaluation includes
GPU synchronization. These are not deployment latencies.

### Shared computation

- Tokenized chunks: 89,957.
- Duplicate tokenizations avoided: 45,262.
- Shared tokenization time: 10.52 seconds.
- Additional dense embeddings: zero.
- Separate corpus-specific BM25 indexes were constructed.

### Findings

- 10K Recall@5 improved from 72.23% to 86.48% (+14.25 percentage points).
- 20K Recall@5 improved from 68.76% to 83.08% (+14.32 percentage points).
- Both corpora exceeded the development objective of 83%.
- The 20K BM25 configuration is provisionally preferred
  under the larger-corpus selection policy.
- Semantic and completeness questions remain challenging.
- Hybrid retrieval must demonstrate measured improvement
  rather than being assumed superior to lexical retrieval.
- Held-out evaluation has not yet been performed.

Measured artifacts:

- [10K BM25 results](../evaluation/results/bm25_fixed_10k/)
- [20K BM25 results](../evaluation/results/bm25_fixed_20k/)

## Hybrid retrieval with reciprocal rank fusion

Dense and BM25 chunk rankings are combined using reciprocal
rank fusion (RRF). Raw cosine similarity and BM25 scores are
not directly compared or normalized.

| Parameter | Initial configuration |
|---|---|
| Fusion method | Reciprocal rank fusion |
| Smoothing constant | 60 |
| Dense weight | 1.0 |
| BM25 weight | 1.0 |
| Dense candidate depth | 100 |
| BM25 candidate depth | 100 |
| Maximum candidate union | 200 |
| Fused candidate depth | 100 |
| Fusion identity | chunk_id |
| Evaluation identity | doc_id |
| Tie-breaking | Best individual rank, then chunk ID |

Each retriever contributes its weight divided by the sum of
the smoothing constant and the candidate's one-based rank.
Missing candidates contribute zero.

Fusion operates on chunk identifiers. Document-level
deduplication occurs afterward during benchmark evaluation.

The implementation reuses existing Pandas operations and
introduces no additional dependencies.

Existing BM25 chunk rankings are retained for fusion experiments.
Dense query embeddings can be shared across the nested corpora.
Document embeddings and indexes do not need to be regenerated.

Cached fusion latency must be distinguished from complete
hybrid retrieval latency.

Ten additional application-specific tests passed, bringing
the local suite to 53 passing tests in 22.81 seconds.

Hybrid retrieval is an experimental configuration. Its
inclusion in the final application depends on measured
Recall@5 and acceptable engineering costs.

## Fixed-chunk hybrid retrieval experiments

### Experimental configuration

Weighted reciprocal rank fusion (RRF) was evaluated on the
existing fixed-token chunks and development question split.
Each retriever contributed at most 100 ranked chunks.
Fusion operated on chunk IDs with smoothing constant 60
and retained at most 100 fused chunks.
Evaluation deduplicated ranked chunks by benchmark document ID.
Recall@5 remained the sole primary quality metric.

All configurations used the same 329 eligible development
questions, corpus records, chunk representation and candidate
depth. Dense and BM25 candidate rankings were reused.
No additional document embeddings or indexes were constructed.

The weighting search was expanded after initial development
results showed that increasing lexical weight improved recall.
Five hybrid ratios were evaluated, rather than claiming an
exhaustive or globally optimal weight search.

### Development retrieval quality

| Method | BM25:Dense | 10K Recall@5 | 20K Recall@5 |
|---|---|---:|---:|
| Dense | 0:100 | 72.23% | 68.76% |
| Equal RRF | 50:50 | 84.53% | 79.91% |
| Weighted RRF | 66.67:33.33 | 87.04% | 83.18% |
| Weighted RRF | 75:25 | 87.60% | 84.00% |
| Weighted RRF | 80:20 | 87.79% | 84.31% |
| Weighted RRF | 90:10 | 87.68% | 84.59% |
| BM25 | 100:0 | 86.48% | 83.08% |

### Best measured fixed-chunk configurations

| Metric | 10K: 80:20 RRF | 20K: 90:10 RRF |
|---|---:|---:|
| recall@5 | 0.8779 | 0.8459 |
| recall@10 | 0.9322 | 0.8958 |
| recall@20 | 0.9449 | 0.9298 |
| recall@50 | 0.9627 | 0.9486 |
| recall@100 | 0.9673 | 0.9611 |
| mrr@5 | 0.8198 | 0.7890 |
| ndcg@5 | 0.8261 | 0.7900 |

### Evidence complementarity

| Candidate coverage | 10K | 20K |
|---|---:|---:|
| Dense candidate recall | 88.94% | 86.70% |
| BM25 candidate recall | 96.73% | 96.11% |
| Combined candidate union recall | 97.49% | 96.81% |
| Equal-weight fused recall | 96.87% | 95.22% |

Dense retrieval contributed exclusive annotated evidence
for four development questions on 10K and three on 20K.
BM25 contributed exclusive annotated evidence for 38 and
45 questions, respectively.
Equal-weight fusion underperformed standalone BM25 at Recall@5.
Increasing lexical weight recovered and improved early ranking
quality without increasing aggregate Recall@100 in the
best measured fixed-chunk configurations.

### Engineering trade-offs

| Resource | 10K | 20K |
|---|---:|---:|
| Dense index | 132.60 MiB | 263.55 MiB |
| BM25 index | 50.55 MiB | 96.60 MiB |
| Combined indexes | 183.15 MiB | 360.14 MiB |
| Best-ratio cached fusion P95 | 11.99 ms | 11.13 ms |

Index storage excludes shared chunk metadata and embedding
model weights. Cached fusion latency measures fusion and
metadata assembly only, not complete hybrid retrieval.
Deployment latency and memory feasibility remain unverified.

### Selection and limitations

The best measured fixed-chunk configurations were 80:20 RRF
for 10K and 90:10 RRF for 20K. Both exceeded the strict
83% development Recall@5 target.
The 20K configuration is the leading quality candidate,
while standalone BM25 remains a lightweight alternative.

Relative to standalone BM25, the best configurations improved
Recall@5 by 1.30 percentage points on 10K and 1.51 percentage
points on 20K. The 20K paired comparison improved eight
questions, declined three and left 318 unchanged.

The expanded weighting search increases development-set
selection bias. Statistical superiority has not been established.
The reported ratios are the best evaluated settings, not
globally optimal weights. No held-out question results were
used to select them.

Further weight tuning is closed. Final retrieval selection
remains subject to chunking comparison and deployment
feasibility before the held-out evaluation.

Aggregate metrics, category results and experiment manifests
are retained in `evaluation/results/`. Per-query metrics,
chunk rankings and candidate coverage remain in ignored
local evaluation artifacts.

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
- [Aggregate metrics](../evaluation/results/historical_experiments/baseline_dense_fixed_10k/aggregate_metrics.json)
- [Category metrics](../evaluation/results/historical_experiments/baseline_dense_fixed_10k/category_metrics.csv)
- [Construction manifest](../evaluation/results/historical_experiments/baseline_dense_fixed_10k/baseline_manifest.json)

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

- [10K baseline results](../evaluation/results/historical_experiments/baseline_dense_fixed_10k/)
- [20K baseline results](../evaluation/results/selected_20k/baseline_dense_fixed_20k/)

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

- [10K BM25 results](../evaluation/results/historical_experiments/bm25_fixed_10k/)
- [20K BM25 results](../evaluation/results/historical_experiments/bm25_fixed_20k/)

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

## Alternative chunking and retrieval comparison

### Experimental protocol

Three chunking strategies were evaluated: fixed-token,
recursive token-aware, and source-aware structural chunking.

All strategies retained the same embedding model, target chunk
size of 384 tokens, target overlap of 64 tokens, maximum model
input of 512 tokens, and original document identifiers.

The alternative strategies were evaluated on both nested
10,000-record and 20,000-record corpora using the same 329
eligible development questions.

Dense and BM25 candidate depths remained 100 chunks each.
Hybrid retrieval retained the top 100 fused chunks using
weighted reciprocal rank fusion with smoothing constant 60.

Previously selected fixed-token fusion weights were retained
for the alternative chunking comparison:

- 10K: BM25 weight 4, dense weight 1.
- 20K: BM25 weight 9, dense weight 1.

These are relative fusion weights, not candidate allocations.
No additional weight tuning was performed for the alternative
chunking strategies.

Recall@5 remains the sole primary selection metric, calculated
over the first five unique benchmark document IDs after
deduplicating the ranked chunks.

### Chunking characteristics

| Strategy | 10K chunks | 20K chunks | Mean input tokens (10K) | Mean input tokens (20K) |
|---|---:|---:|---:|---:|
| Fixed-token | 45,262 | 89,957 | 360.82 | Approximately 360 |
| Recursive | 47,050 | 93,401 | 320.51 | 320.69 |
| Source-aware | 51,297 | 101,960 | 291.16 | 290.95 |

Both alternative strategies passed original-text coverage,
offset alignment, token-budget, nested-corpus alignment,
and artifact checksum validation.

No document required fixed-token fallback during the
alternative chunking experiments.

Source-aware chunking uses limited structural heuristics
based on observed source formatting. It is not a complete
parser for every enterprise document format.

### Development retrieval results

All values below are Recall@5 percentages.

| Chunking | Retrieval | 10K | 20K |
|---|---|---:|---:|
| Fixed-token | Dense | 72.2297 | 68.7618 |
| Fixed-token | BM25 | 86.4828 | 83.0803 |
| Fixed-token | Weighted hybrid | 87.7878 | 84.5874 |
| Recursive | Dense | 72.1326 | 67.6431 |
| Recursive | BM25 | 86.8104 | 84.0512 |
| Recursive | Weighted hybrid | **89.4844** | **85.2442** |
| Source-aware | Dense | 71.4487 | 67.2276 |
| Source-aware | BM25 | 86.2140 | 82.0769 |
| Source-aware | Weighted hybrid | 88.6025 | 84.8001 |

The fixed-token hybrid rows represent the best previously
evaluated weights for each corpus size.

Including earlier fusion-weight experiments, 26 retrieval
configurations have been evaluated on the development set.

### Leading configurations

Recursive weighted hybrid retrieval achieved the highest
measured development Recall@5 on both corpus sizes.

| Metric | Dense baseline 10K | Recursive hybrid 10K | Dense baseline 20K | Recursive hybrid 20K |
|---|---:|---:|---:|---:|
| Recall@5 (%) | 72.2297 | 89.4844 | 68.7618 | 85.2442 |
| Recall@10 (%) | 79.7601 | 93.2605 | 74.2029 | 89.9288 |
| Recall@20 (%) | 82.2571 | 95.1014 | 79.7213 | 93.2959 |
| Recall@50 (%) | 87.6362 | 96.6305 | 83.8157 | 95.3463 |
| Recall@100 (%) | 88.9364 | 97.6791 | 86.7032 | 96.6381 |
| MRR@5 | 0.6901 | 0.8350 | 0.6488 | 0.8008 |
| nDCG@5 | 0.6832 | 0.8412 | 0.6392 | 0.8035 |

Compared with the original dense baselines, Recall@5
improved by approximately 17.25 percentage points on 10K
and 16.48 percentage points on 20K.

Compared with the best fixed-token hybrid configurations,
recursive hybrid improved Recall@5 by approximately
1.70 percentage points on 10K and 0.66 percentage points
on 20K.

The improvements are measured development-set differences.
Statistical superiority has not been established.

### Negative findings and trade-offs

Neither alternative chunking strategy improved standalone
dense Recall@5 relative to fixed-token chunking.

Source-aware BM25 reduced Recall@5 on both corpus sizes.
Its 20K score of 82.0769% did not exceed the development
target.

However, source-aware hybrid retrieval reached 84.8001%
on 20K, demonstrating why standalone BM25 screening was
not used to eliminate this strategy from hybrid evaluation.

Recursive BM25 improved Recall@5 and Recall@100 on both
corpora, although some question categories and secondary
ranking metrics regressed.

These are experimental findings rather than implementation
failures. The affected configurations completed their
validation and evaluation procedures successfully.

### Candidate coverage

| Recursive hybrid metric | 10K | 20K |
|---|---:|---:|
| Dense/BM25 union candidate recall (%) | 97.8311 | 97.0332 |
| Fused top-100 candidate recall (%) | 97.6791 | 96.6381 |
| Recall@5 (%) | 89.4844 | 85.2442 |

The difference between candidate coverage and Recall@5
indicates remaining ranking headroom. It does not establish
that a cross-encoder reranker would recover that evidence
or improve the primary metric.

### Computational reuse

Each alternative strategy processed the larger nested
corpus once. The smaller corpus was extracted as an
identical prefix of the corresponding chunk collection.

| Chunking computation | Document-strategy operations |
|---|---:|
| Independent construction of all four collections | 60,000 |
| Actual construction using nested reuse | 40,000 |
| Avoided operations | 20,000 |

This avoided one third of the otherwise required document
chunking operations.

Embedding reuse required exact equality of the original
embedding text under the same model revision and embedding
configuration. Existing vectors were reconstructed from
the corresponding FAISS index positions.

| Embedding computation | Operations |
|---|---:|
| Independent construction of all four collections | 293,708 |
| Nested corpus reuse only | 195,361 |
| Actual new embeddings | 142,569 |
| Avoided operations relative to independent construction | 151,139 |

Exact-text reuse avoided 52,792 additional embedding
operations after nested corpus reuse.

Overall, 51.46% of the independent embedding operations
were avoided. This is an operation-count reduction, not a
measured wall-clock speedup against four independent runs.

| Shared 20K construction | Recursive | Source-aware |
|---|---:|---:|
| Existing baseline vectors reused | 800 | 669 |
| Previous strategy vectors reused | 0 | 51,309 |
| Within-strategy duplicate vectors reused | 9 | 5 |
| New embeddings generated | 92,592 | 49,977 |
| GPU embedding time (seconds) | 2,082.94 | 921.99 |

Actual combined GPU embedding time was approximately
50.08 minutes using one Kaggle T4 GPU.

All four alternative dense indexes were independently
persisted, reloaded, and validated. The smaller indexes
do not require the larger indexes at retrieval time.

The final alternative dense and hybrid evaluation reused
existing query embeddings and BM25 rankings, requiring no
additional embedding computation or index construction.

### Retrieval artifact storage

All values are in MiB.

| Strategy | Corpus | Dense index | Metadata | BM25 index |
|---|---|---:|---:|---:|
| Fixed-token | 10K | 132.60 | 29.94 | 50.55 |
| Recursive | 10K | 137.84 | 29.47 | 47.82 |
| Source-aware | 10K | 150.28 | 29.41 | 47.63 |
| Fixed-token | 20K | 263.55 | 59.23 | 96.60 |
| Recursive | 20K | 273.64 | 58.27 | 91.32 |
| Source-aware | 20K | 298.71 | 58.15 | 90.95 |

Recursive hybrid requires approximately 215.13 MiB of
retrieval artifacts on 10K and 423.22 MiB on 20K.

These values exclude model weights, runtime memory,
manifests, and application overhead.

### BM25 latency

| Strategy | 10K p95 (ms) | 20K p95 (ms) |
|---|---:|---:|
| Fixed-token | 4.8599 | 6.3302 |
| Recursive | 5.0480 | 6.5219 |
| Source-aware | 5.2233 | 6.4833 |

These are notebook retrieval measurements including
ranking capture. They are not deployed application latency.

Alternative dense evaluation used batched search with
cached query embeddings. Hybrid evaluation measured
cached fusion and metadata attachment separately.

Full online retrieval latency and deployment memory
feasibility remain to be measured before configuration
freezing.

### Development selection and stopping decision

Both leading recursive hybrid configurations exceed the
strict development Recall@5 target of 83%.

Under the predefined corpus selection policy, the 20K
recursive hybrid configuration is the preferred deployment
candidate, subject to engineering feasibility.

The 10K recursive hybrid configuration remains the
smaller-corpus candidate.

No further retrieval quality optimization is currently
planned. Cross-encoder reranking was not evaluated because
the development target was exceeded and an additional
model would introduce computational and deployment costs.

This decision does not imply that reranking cannot improve
retrieval quality.

### Evaluation limitations

The reported scores are development-set results from
evidence-preserving, benchmark-conditioned corpus subsets.

Repeated development experiments and fusion-weight
selection may introduce selection optimism.

The results must not be interpreted as official full-corpus
EnterpriseRAG-Bench leaderboard scores.

Held-out retrieval evaluation has not yet been performed.
Final retrieval configurations will be frozen before
held-out evaluation.

### Reproducible results

The 12 alternative retrieval experiments retain all 25
aggregate ranking metrics, category-level results, and
configuration manifests under `evaluation/results/`.

Combined chunking, embedding reuse, storage, and retrieval
comparison tables are available under
`evaluation/chunking_experiments/`.

Detailed per-question metrics, ranked chunk lists, and
candidate coverage records are retained in ignored local
evaluation artifacts rather than committed to Git.

## Cross-encoder reranking and candidate-depth investigation

### Motivation and experimental protocol

The recursive weighted hybrid configurations exceeded the
strict development Recall@5 minimum of 83% on both corpora.
However, this threshold is a minimum acceptable quality
criterion, not an optimization ceiling.

The remaining difference between Recall@5 and Recall@100
motivated a controlled cross-encoder experiment. This
investigation supersedes any earlier preliminary decision
to stop before evaluating reranking.

The experiment used the same 329 eligible development
questions, recursive chunks, dense and lexical candidate
depths, and weighted reciprocal rank fusion configurations.

| Parameter | Setting |
| --- | --- |
| Reranker | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Model revision | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| Maximum input length | 512 tokens |
| Scoring batch size | 64 |
| Dense candidate depth | 100 chunks |
| BM25 candidate depth | 100 chunks |
| Fused candidate depth | 100 chunks |
| RRF smoothing | 60 |
| 10K BM25:dense weights | 4:1 |
| 20K BM25:dense weights | 9:1 |
| Tested reranking depths | 10, 20, 50, 100 chunks |
| Control | Original hybrid ordering |
| Primary metric | Document-level Recall@5 |

The cross-encoder scored query-passage pairs containing the
original document title and chunk content. Equal reranker
scores were resolved using the original retrieval rank.

Partial reranking reordered only the selected prefix and
preserved the original ordering of the remaining candidates.
The full 100-chunk candidate set was retained for evaluation.

Document-level metrics deduplicated benchmark document IDs
after chunk ranking. Reranking depth therefore refers to
chunks, not unique documents.

### Development results

| Reranking depth | 10K Recall@5 | 10K change (pp) | 20K Recall@5 | 20K change (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 89.4844% | +0.0000 | 85.2442% | +0.0000 |
| 10 | 87.6172% | -1.8671 | 84.1171% | -1.1272 |
| 20 | 86.4209% | -3.0635 | 83.5857% | -1.6586 |
| 50 | 85.3503% | -4.1341 | 82.0743% | -3.1699 |
| 100 | 83.8837% | -5.6007 | 81.4943% | -3.7499 |

Every tested nonzero reranking depth reduced Recall@5 on
both corpora. Shallower reranking mitigated the regression
but did not eliminate it.

The best measured depth was zero for both corpora.

Full-depth reranking reduced Recall@5 by 5.6007 percentage
points on 10K and 3.7499 percentage points on 20K.

At depth 10, the corresponding regressions were smaller:
1.8671 and 1.1272 percentage points.

Candidate sets and per-query Recall@100 were preserved
throughout the experiments. Recall@100 remained 97.6791%
for 10K and 96.6381% for 20K.

The observed regression therefore concerns ranking quality
rather than removal of available candidate evidence.

### Paired and category-level analysis

Full-depth reranking improved Recall@5 for 15 questions
and degraded it for 44 questions on 10K. The remaining
270 questions were unchanged.

On 20K, 19 questions improved, 43 declined, and 267
were unchanged.

The reranker improved selected categories at particular
depths, including conflicting-information and constrained
questions on 10K. These improvements did not translate
into higher aggregate Recall@5.

Semantic retrieval declined at every tested nonzero depth
on both corpora. This category contains 88 of the 329
eligible development questions.

The precise model-level cause remains unconfirmed.
Training-domain mismatch and differences between
chunk-level relevance scoring and document-level
evaluation are possible explanations, not established
root causes.

Category-dependent reranking was not introduced because
benchmark category labels are not automatically available
for real user queries.

### Computational efficiency

The two full-depth evaluations required 65,800 independent
query-passage scoring operations without reuse.

Exact query-passage deduplication reduced this to 47,036
unique scoring operations, avoiding 18,764 computations
(28.52%).

Measured GPU scoring time was 221.90 seconds, with a
throughput of approximately 211.97 pairs per second.

The observed process peak GPU allocation was 1.083 GiB.
This includes other allocations in the experiment process
and is not an isolated reranker memory measurement.

Only 48 unique input pairs exceeded the 512-token input
limit, approximately 0.102% of the scored pairs. The
effect of truncation on retrieval quality was not isolated.

The six additional partial-depth configurations reused
existing scores and required no additional neural inference,
document embeddings, query embeddings or index construction.

Offline scoring throughput is not equivalent to interactive
retrieval latency. Online reranker latency was not measured
because the tested configuration was rejected on quality
grounds.

### Selection decision and limitations

The tested cross-encoder is excluded from the retained
retrieval pipeline for both corpora.

The reusable implementation and its tests remain in the
repository to preserve reproducibility and experimental
history.

The retained development configurations are:

- 10K: recursive weighted hybrid, Recall@5 of 89.4844%.
- 20K: recursive weighted hybrid, Recall@5 of 85.2442%.

The 20K configuration remains the preferred deployment
candidate, subject to resource feasibility.

A total of 34 retrieval configurations have now been
evaluated on the development split, including eight
nonzero-depth reranking configurations.

The additional depth comparison expands the development
selection search and may increase selection optimism.
These results do not establish held-out generalization
or global optimality.

No further reranking-depth tuning is planned. This
decision concerns the tested model and ranking strategy,
not cross-encoder reranking in general.

Final deployment configuration freezing and held-out
evaluation remain pending.

### Reproducible evidence

- [Reranking decision](../evaluation/results/historical_experiments/reranking_comparison/decision_summary.json)
- [Complete depth comparison](../evaluation/results/historical_experiments/reranking_comparison/depth_comparison/depth_quality_comparison.csv)
- [Category comparison](../evaluation/results/historical_experiments/reranking_comparison/depth_comparison/depth_category_comparison.csv)
- [Shared scoring manifest](../evaluation/results/historical_experiments/reranking_comparison/scoring_manifest.json)
- [Failure log](FAILURE_LOG.md)

Aggregate metrics, category metrics and experiment
manifests are retained for all eight configurations.
Detailed per-query results and chunk rankings remain
in the ignored local artifacts directory.

## Online retrieval and CPU deployment feasibility

### Objective

The retained recursive weighted hybrid configurations
were evaluated using online query embedding and retrieval
to measure interactive latency and validate CPU execution.

These measurements reuse the existing document embeddings,
dense indexes and BM25 indexes. They do not represent
additional retrieval configuration tuning.

### Benchmark protocol

Both corpora were evaluated using the same 329 eligible
development questions and the retained retrieval settings.

The GPU-assisted benchmark used GPU query embedding and
CPU-based FAISS and BM25 retrieval.

The CPU-only benchmark used fresh sequential subprocesses
with CUDA access disabled, two PyTorch computation threads,
two FAISS threads and three warm-up queries per corpus.

Query embeddings were generated online without caching.

Latency includes query embedding, dense retrieval, lexical
retrieval, rank fusion and metadata attachment. It excludes
model loading, generation, network communication and UI
processing.

### Quality and latency results

| Metric | 10K | 20K |
| --- | ---: | ---: |
| GPU-assisted Recall@5 | 89.4844% | 85.2442% |
| CPU Recall@5 | 89.4844% | 85.2442% |
| CPU Recall@100 | 97.6791% | 96.6381% |
| GPU-assisted p50 latency | 44.72 ms | 59.38 ms |
| GPU-assisted p95 latency | 51.77 ms | 67.42 ms |
| CPU mean latency | 113.79 ms | 129.58 ms |
| CPU p50 latency | 111.55 ms | 126.87 ms |
| CPU p95 latency | 138.17 ms | 156.98 ms |
| CPU-GPU Recall@5 change | 0.0000 pp | 0.0000 pp |
| Queries with changed Recall@5 | 0 | 0 |

CPU execution preserved per-query Recall@5 on both corpora.
This does not establish exact equality of all floating-point
scores or complete chunk rankings.

Both configurations exceed the strict development
Recall@5 minimum of 83%.

### Resource measurements

| Metric | 10K | 20K |
| --- | ---: | ---: |
| Indexed chunks | 47,050 | 93,401 |
| Retrieval artifacts | 215.13 MiB | 423.22 MiB |
| Cached model load time | 2.36 s | 2.38 s |
| Original warm RSS | 2631.55 MiB | 2953.30 MiB |
| Focused audit warm RSS | 2169.34 MiB | 2486.52 MiB |
| Reliable peak RSS | Not established | Not established |

Artifact sizes include the dense index, chunk metadata and
native BM25 index files, but exclude embedding model weights.

Resident memory includes the Python process and its loaded
libraries. Warm RSS is not equivalent to peak RSS or the
complete deployed application's memory requirement.

### Memory measurement limitation

The original CPU benchmarks reported an identical OS
high-water RSS value of approximately 7,995.85 MiB for
both corpora.

A focused audit established that this value was already
present at subprocess startup, when actual resident memory
was approximately 23 MiB.

This suggests inherited or environment-specific high-water
accounting. The exact underlying cause was not confirmed.

The original measurements are preserved for transparency,
but the high-water value is not used as a reliable
retrieval-specific peak memory estimate.

The focused audit disabled optional TensorFlow and Flax
backends and excluded the evaluation module. Its lower
warm RSS values therefore reflect a different import
environment. Individual contributions were not isolated.

The audit did not repeat the full evaluation or regenerate
document embeddings or indexes.

### Deployment feasibility and selection status

The 20K configuration remains the preferred candidate.
It exceeds the minimum development quality criterion and
provides twice the corpus record coverage of 10K.

CPU retrieval latency remains below 160 ms at p95 for
both measured configurations in the Kaggle environment.

These results establish CPU execution feasibility in the
measured environment, not compatibility with a specific
hosting tier.

The complete application will additionally require
generation, UI processing and runtime resource headroom.

Final corpus selection and configuration freezing remain
pending. No held-out questions were evaluated during
these investigations.

### Reproducible evidence

- [Online CPU comparison](../evaluation/results/historical_experiments/retrieval_feasibility/online_cpu_comparison.csv)
- [CPU feasibility summary](../evaluation/results/historical_experiments/retrieval_feasibility/cpu_feasibility_summary.csv)
- [Memory audit](../evaluation/results/historical_experiments/retrieval_feasibility/memory_audit.json)
- [Feasibility manifest](../evaluation/results/historical_experiments/retrieval_feasibility/feasibility_manifest.json)

## Frozen retrieval configurations

The retrieval configurations were frozen after evaluating
34 development configurations and completing online
GPU-assisted and CPU-only retrieval validation.

The freeze precedes held-out retrieval evaluation.

| Corpus | Dense baseline Recall@5 | Final hybrid Recall@5 | Improvement |
| --- | ---: | ---: | ---: |
| 10K | 72.2297% | 89.4844% | +17.2547 pp |
| 20K | 68.7618% | 85.2442% | +16.4825 pp |

Both final configurations exceed the strict development
Recall@5 minimum of 83%.

The 20K recursive weighted hybrid configuration is the
selected deployment target under the development-based
corpus selection policy. The 10K configuration is retained
for comparative evaluation.

The tested cross-encoder reranker is disabled.

### Frozen settings

- Fixed token-window chunking for the original baselines.
- Recursive chunking for the retained configurations.
- Content token budget of 384 and target overlap of 64.
- Pinned BGE-base-en-v1.5 model revision.
- Normalized 768-dimensional embeddings.
- Exact FAISS IndexFlatIP dense retrieval.
- Lucene BM25 with k1=1.5 and b=0.75.
- Candidate depth of 100 per retrieval method.
- Weighted reciprocal rank fusion with smoothing of 60.
- BM25-to-dense weights of 4:1 for 10K and 9:1 for 20K.
- Maximum final candidate depth of 100 chunks.
- No cross-encoder reranking.

### Held-out evaluation protocol

The four frozen configurations will be evaluated on
141 eligible questions from the 150-question held-out
split.

Recall@5 is the sole primary retrieval metric.
Ranked chunks are deduplicated by benchmark document ID
before applying document-level evaluation cutoffs.

The held-out results will not determine retrieval
configuration or corpus selection.

The nested corpora are benchmark-conditioned because
evidence IDs from both question splits were preserved
during corpus construction. The evaluation measures
unseen-query generalization over those corpora, not
official full-corpus benchmark performance.

### Artifact provenance and deployment limitations

The frozen manifest records exact model revisions,
dataset identity, corpus fingerprints, ordered chunk
fingerprints and SHA256 identities for 20 artifact files.

The artifact checksums were generated in Kaggle and
will be revalidated before held-out retrieval.

Hosting platform compatibility remains unverified,
and reliable peak process RSS has not been established.

Any subsequent corpus change required by an actual
hosting constraint must be documented independently
of held-out retrieval quality.

- [Frozen retrieval configuration](../evaluation/frozen_retrieval_config.json)

Manifest SHA256: `52c8d79c7f81fa66966323f2c69f5450c313b9927673388511a3872eb908ea99`

Source repository commit: `65a75cfdf840c04c8434d7e3fe16f54f34ad0938`

## Final held-out retrieval evaluation

### Evaluation integrity

All four configurations were evaluated after the
configuration freeze was committed to the repository.

The freeze commit is `116d83b6ab11a8cc1c77480289c01b0e2eb9ef34`.

All 20 frozen artifact identities were verified in Kaggle
before retrieval. The evaluation used 141 eligible
questions from the 150-question held-out split.

Nine questions without annotated evidence IDs were
excluded from document-level retrieval metrics.

Query embeddings were computed once and shared across
the four compatible configurations. No document embeddings,
indexes or reranker scores were regenerated.

The evaluation produced 564 query-configuration results
and 56,400 ranked chunks.

### Primary metric results

| Configuration | Development Recall@5 | Held-out Recall@5 | Generalization change | Held-out Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| baseline_dense_fixed_10k | 72.2297% | 71.7021% | -0.5276 pp | 90.6225% |
| baseline_dense_fixed_20k | 68.7618% | 64.3203% | -4.4414 pp | 87.8546% |
| hybrid_recursive_10k | 89.4844% | 85.5004% | -3.9840 pp | 97.7147% |
| hybrid_recursive_20k | 85.2442% | 78.9500% | -6.2943 pp | 94.1686% |

Both optimized configurations improve substantially over
their respective dense baselines on held-out questions.

The selected 20K configuration exceeds the strict 83%
development minimum but achieves 78.9500% held-out
Recall@5. The observed generalization decline is
approximately 6.29 percentage points.

The held-out result is below the development reference
threshold and is reported as a quality limitation.

### Recall across retrieval cutoffs

| Metric | 10K baseline | 20K baseline | 10K final | 20K final |
| --- | ---: | ---: | ---: | ---: |
| Recall@5 | 71.7021% | 64.3203% | 85.5004% | 78.9500% |
| Recall@10 | 76.8322% | 71.9858% | 91.2136% | 84.5843% |
| Recall@20 | 82.6340% | 77.1277% | 93.2132% | 89.4110% |
| Recall@50 | 89.1154% | 84.9389% | 96.2963% | 93.9224% |
| Recall@100 | 90.6225% | 87.8546% | 97.7147% | 94.1686% |

### Paired baseline-to-final improvements

| Corpus | Absolute improvement | Relative improvement | Improved queries | Declined queries | Unchanged queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10K | +13.7983 pp | 19.2439% | 32 | 8 | 101 |
| 20K | +14.6296 pp | 22.7450% | 34 | 7 | 100 |

These paired results describe observed changes in
per-query Recall@5. No statistical significance claim
is made.

### Selected 20K category-level results

| Category | Questions | Baseline Recall@5 | Final Recall@5 | Final Recall@100 | Improvement |
| --- | ---: | ---: | ---: | ---: | ---: |
| semantic | 37 | 21.6216% | 51.3514% | 83.7838% | +29.7297 pp |
| completeness | 6 | 31.6667% | 57.4074% | 79.6296% | +25.7407 pp |
| project_related | 12 | 69.0972% | 82.2917% | 100.0000% | +13.1944 pp |
| basic | 53 | 79.2453% | 86.7925% | 98.1132% | +7.5472 pp |
| constrained | 9 | 100.0000% | 100.0000% | 100.0000% | +0.0000 pp |
| conflicting_info | 6 | 75.0000% | 100.0000% | 100.0000% | +25.0000 pp |
| miscellaneous | 6 | 100.0000% | 100.0000% | 100.0000% | +0.0000 pp |
| intra_document_reasoning | 12 | 91.6667% | 100.0000% | 100.0000% | +8.3333 pp |

Semantic retrieval remains the largest observed weakness
in the selected configuration despite a substantial
improvement over the original baseline.

Completeness questions also have relatively low recall,
but the category contains only six eligible questions.

Perfect retrieval recall in small categories does not
establish perfect generalization or answer correctness.

### Evidence coverage and ranking limitations

| Corpus | Complete at 5 | Partial at 5 | None at 5 | Missing at 100 | Additional evidence beyond 5 | Both limitations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10K | 114 | 11 | 16 | 4 | 25 | 2 |
| 20K | 105 | 10 | 26 | 9 | 28 | 1 |

For the selected 20K configuration, 36 questions lack
some or all annotated evidence in the first five unique
documents.

Of these questions, 27 have additional evidence beyond
cutoff five and complete evidence by cutoff 100.
Eight have missing evidence at cutoff 100 without
additional evidence beyond cutoff five.
One exhibits both limitations.

Candidate coverage here refers to the retained final
ranking, not the full pre-fusion candidate union.

These observations distinguish evidence availability
from ranking limitations without establishing the
underlying cause of individual failures.

### Final retrieval selection

The 20K recursive weighted hybrid configuration remains
the selected deployment target.

The selection was established using development quality
and measured CPU resources before held-out evaluation.

The 10K configuration achieved higher held-out recall,
but the held-out results were not used to change the
frozen selection.

No post-held-out retrieval tuning was performed.

The selected configuration retains recursive chunking,
normalized BGE-base embeddings, exact FAISS retrieval,
Lucene BM25, weighted reciprocal rank fusion with a
BM25-to-dense weight ratio of 9:1, and no reranker.

### Limitations

- The corpora are benchmark-conditioned and preserve
  annotated evidence IDs from both question splits.
- The results measure unseen-query generalization over
  the sampled corpora, not official full-corpus scores.
- Relevance annotations may be incomplete.
- The selected configuration has a measurable
  development-to-held-out generalization gap.
- Category sample sizes vary substantially.
- Offline evaluation with shared query embeddings does
  not measure interactive retrieval latency.
- Actual hosting compatibility and reliable peak RSS
  remain unverified.
- Retrieval recall does not establish generation
  correctness, faithfulness or citation quality.

### Reproducible evidence

- [Held-out summary](../evaluation/results/historical_experiments/heldout/heldout_summary.csv)
- [Evaluation manifest](../evaluation/results/historical_experiments/heldout/evaluation_manifest.json)
- [Paired improvement analysis](../evaluation/results/historical_experiments/heldout/analysis/baseline_final_comparison.csv)
- [Category comparison](../evaluation/results/historical_experiments/heldout/analysis/category_comparison.csv)
- [Evidence failure analysis](../evaluation/results/historical_experiments/heldout/analysis/failure_summary.csv)
- [Final retrieval decision](../evaluation/results/historical_experiments/heldout/analysis/final_retrieval_decision.json)

## Standalone retrieval engine verification

The selected 20K hybrid retrieval configuration was packaged as
an independent persistent retrieval bundle and verified before
application integration.

The bundle contains the FAISS index, chunk metadata, BM25 index,
and artifact provenance manifest. The embedding model is loaded
separately using its frozen revision.

The selected archive occupies approximately 423.23 MiB.
All eight packaged artifact checksums were verified against the
committed configuration freeze.

The reusable retrieval engine in `src/engine.py` loads the
persistent artifacts once, validates their identities and
metadata ordering, and delegates retrieval to the existing
dense, lexical, and weighted reciprocal rank fusion modules.

The default application configuration is exclusively 20K.
Historical corpus comparisons are retained for reproducibility.

### Local CPU functional verification

The selected bundle was successfully loaded and queried on a
Windows development machine with 8 GB installed RAM.

| Parameter | Observed value |
|---|---:|
| PyTorch version | 2.16.0+cpu |
| PyTorch threads | 2 |
| FAISS threads | 2 |
| Corpus records | 20,000 |
| Indexed chunks | 93,401 |
| Embedding dimension | 768 |
| Engine initialization | 11.603 s |
| Functional retrieval checks | 3/3 passed |
| Configurable output depth consistency | Passed |
| Automated tests | 89 passed |

Three development questions were used for functional verification.

| Question ID | Retrieved chunks | Unique documents | Latency (ms) |
|---|---:|---:|---:|
| qst_0001 | 100 | 76 | 10351.15 |
| qst_0003 | 100 | 67 | 499.25 |
| qst_0004 | 100 | 33 | 773.69 |

The first query was substantially slower than subsequent queries.
First-inference initialization is a possible explanation, but the
cause was not independently isolated.

These observations establish local functional compatibility.
They are not a formal latency benchmark, peak memory measurement,
or replacement for the development and held-out evaluations.

No held-out questions were used during functional verification.
No document embeddings were regenerated, no indexes were rebuilt,
and no frozen retrieval settings were changed.

The embedding model emitted a nonfatal method deprecation warning.
The evaluated implementation was retained unchanged.

Public artifact redistribution permission and actual hosting
compatibility remain separate deployment requirements.

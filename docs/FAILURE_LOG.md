# Engineering failure log

## F001 - Conflicting document identifiers

### Problem

Dataset validation detected four document IDs associated with distinct
source records. The initial corpus construction stopped rather than
silently discarding conflicting records.

### Evidence

- Four conflicting IDs across eight document rows.
- Three conflicts involved different source types.
- One conflict involved two Jira records sharing the same ID.
- The Jira ID was referenced by benchmark question `qst_0413`,
  categorized as `conflicting_info`.

The upstream cause of the identifier collisions is unknown.

### Impact

Deduplicating by the original document ID could remove supporting
evidence and introduce ambiguous indexing behavior.

### Resolution

- Excluded six rows belonging to three non-evidence conflicting IDs.
- Preserved both variants of the evidence-related conflicting ID.
- Introduced unique internal `record_id` values.
- Retained original `doc_id` values for benchmark compatibility.

### Verified outcome

- 511,956 available records after conflict resolution.
- All 722 required evidence IDs preserved across 723 records.
- Both corpora contain unique internal record identifiers.
- No missing required evidence.
- Nested corpus and saved artifact validations passed.

### Remaining limitation

The original benchmark relevance annotation cannot distinguish between
the two preserved variants of the shared document ID.

## F002 - Cross-encoder reranking degraded top-five retrieval

**Phase:** Retrieval optimization and finalization.

**Status:** Resolved by rejecting the tested reranking
configuration.

### Attempted optimization

A pinned MS MARCO MiniLM-L6-v2 cross-encoder was evaluated
to improve top-five ranking within the existing recursive
weighted hybrid candidate sets.

The investigation covered reranking depths of 10, 20,
50 and 100 chunks on both nested corpora.

### Observed failure

Every tested nonzero depth reduced development Recall@5.

| Corpus | Hybrid | Depth 10 | Depth 20 | Depth 50 | Depth 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10K | 89.4844% | 87.6172% | 86.4209% | 85.3503% | 83.8837% |
| 20K | 85.2442% | 84.1171% | 83.5857% | 82.0743% | 81.4943% |

Full-depth reranking produced regressions of 5.6007
and 3.7499 percentage points respectively.

### Investigation and cause

The implementation passed its focused tests and relevance
scores were finite and correctly mapped to the original
candidates.

Candidate preservation and per-query Recall@100
preservation checks passed. Partial reranking also
preserved the original tail ordering.

The confirmed failure mechanism is weaker top-five
ordering of the existing candidates. The underlying
model-level cause was not established.

Shallower reranking reduced the regression but did not
outperform the original hybrid ordering.

### Resolution

Disable the tested cross-encoder in the retained retrieval
configurations for both corpora.

Preserve the reusable implementation, tests and complete
experimental evidence. Avoid additional model inference
or depth tuning without a new, specific justification.

### Verified outcome

The retained recursive weighted hybrid configurations
achieved development Recall@5 of 89.4844% on 10K and
85.2442% on 20K.

Both exceed the strict 83% minimum.

The decision removes the additional reranker inference
and model-loading requirements from the retained pipeline.

Held-out evaluation remains pending.

**Evidence:** [Consolidated reranking decision](../evaluation/results/historical_experiments/reranking_comparison/decision_summary.json).

## F003 - Historical notebook triggered repository lint checks

### Problem

GitHub Actions run 52622649105 failed after committing the
historical retrieval experiment notebook.

### Cause

Ruff included the archived notebook in application lint checks.
The notebook contained 79 lint findings, including repeated
imports and import-order violations from incremental experiments.

### Resolution

Exclude only the historical retrieval notebook from Ruff
linting and formatting. Preserve its executed source, recorded
outputs and measured results.

Continue enforcing lint, formatting and tests for application
source code.

Validate notebook JSON and Python syntax separately.

No retrieval configuration, benchmark result or runtime
artifact was modified.

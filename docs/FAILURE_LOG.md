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

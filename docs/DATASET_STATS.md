# Aggregate Dataset Statistics

Measured from the local corpus on 2026-12-15. These are aggregate counts only; transcript text is not included. The raw transcripts, intermediate text, and generated dataset are ignored by Git and are not part of this repository snapshot.

## Source collection

| Metric | Count |
|---|---:|
| Raw transcript records | 1,911 |
| Valid structured JSON records | 1,911 |
| Auto-caption records | 1,717 |
| Human-caption records | 194 |
| Languages | 6 |

| Language | Records |
|---|---:|
| English (`en`) | 1,872 |
| English (UK) (`en-GB`) | 26 |
| Spanish (`es`) | 7 |
| Russian (`ru`) | 4 |
| Hindi (`hi`) | 1 |
| Tamil (`ta`) | 1 |

## K-only JSONL dataset

| Split | Source documents | Examples | Words | Observed words/example |
|---|---:|---:|---:|---:|
| Train | 1,846 | 12,010 | 7,861,817 | 121–700 |
| Validation | 38 | 231 | 149,822 | 122–700 |
| Test | 19 | 121 | 79,524 | 187–700 |
| **Total** | **1,903** | **12,362** | **8,091,163** | **121–700** |

Approximate token count: 10,680,335, estimated from split word totals at 1.32 tokens per word. This is a planning estimate, not a tokenizer measurement.

Of the 1,911 K-only input documents, 7 were skipped for being under 120 words and 1 was skipped as an exact normalized duplicate.

## Validation

Command: `python scripts/validate_k_only_dataset.py data/k_only_completion`

| Check | Result |
|---|---|
| Every split row parses as JSON | Pass |
| Every row has non-empty `text` | Pass |
| All examples are within 120–700 words | Pass |
| JSONL rows match manifest rows per split | Pass: 12,362 / 12,362 |
| Source documents overlap between splits | None |
| Source hashes overlap between splits | None |
| Validator errors | 0 |

The report was produced by the read-only validator. To reproduce the dataset in a separate output directory, run `python scripts/build_k_only_dataset.py --input k_only --out /tmp/k_only_completion`, then validate that output with the same validator command and path. The builder overwrites generated files in its selected output directory; it does not modify input transcripts.

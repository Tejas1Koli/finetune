# Dataset Card: K-only Transcript Corpus

## Summary

This project processes transcript text into K-only documents and deterministic JSON Lines splits. The corpus is designed to demonstrate transcript cleanup, deduplication, chunking, provenance, and split validation. It is not a public release of the transcript text.

## Sources and scale

The local source collection contains 1,911 transcript records associated with YouTube videos. The records contain video metadata and caption segments; 1,717 are marked as auto-generated captions and 194 as human captions. The source language metadata is: English 1,872; English (UK) 26; Spanish 7; Russian 4; Tamil 1; Hindi 1.

The reported K-only dataset was built from 1,911 existing plain-text files in the local `k_only/` directory. After filtering, 1,903 source documents contributed 12,362 examples.

## Processing

- `scripts/extract_k_only.py` reads plain-text files under `clean transcript/`, removes Q turns up to the next K marker, strips K labels and bracketed cues, and writes to `clean transcript/k_only/`.
- `scripts/build_k_only_dataset.py` reads plain-text files from `k_only/` by default. It normalizes common ASR spellings and cues, skips documents shorter than 120 words, removes exact normalized duplicates, chunks by sentence into 120–700 word examples, and writes JSONL splits plus a provenance manifest and aggregate stats.
- The split is deterministic with seed 42. Source documents are split before chunking: 2% validation, 1% test, and the remainder train. This keeps chunks from a single source document in one split.
- `scripts/validate_k_only_dataset.py` checks JSONL syntax, non-empty text, word bounds, manifest counts, and source/hash separation between splits.
- `scripts/prepare_dataset.py` is a separate path that reads structured raw transcript JSON records directly and creates manual/full completion and chat variants.

The repository includes a separate, conservative caption-fetching utility in `fetcher/`; it expects a locally supplied video list and does not include that list or fetched records. The repository does not include a script for generating the intermediate `clean transcript/` directory. The K-only builder can use either the existing root `k_only/` directory or another text directory supplied with `--input`.

## Splits and format

Each JSONL row is an object with a single `text` string. The actual dataset has 12,010 train rows, 231 validation rows, and 121 test rows. A short schema-only synthetic example is available at [examples/synthetic_k_only.jsonl](../examples/synthetic_k_only.jsonl); it is not taken from the corpus and is intentionally shorter than the dataset's chunk bounds.

See [DATASET_STATS.md](DATASET_STATS.md) for measured aggregate counts and validation results.

## Limitations

- Auto-generated captions can contain recognition errors, omitted words, and incorrect punctuation. Some punctuation and wording normalization is heuristic.
- Speaker-turn removal relies on literal `Q:` and `K:` labels; unlabeled or inconsistently labeled turns may not be classified correctly.
- The K-only build does not filter by language, so non-English source documents may remain.
- The local source data and generated splits are excluded from Git. Reported counts describe the local dataset checked on 2026-12-15; they are not a guarantee about another copy.
- The repository's MIT license applies to code, not to the underlying talks or transcript text. Rights to redistribute the source material must be established separately. No source transcript text is included in this repository's sample.
- This is a data-processing example, not a claim that the dataset is error-free or suitable for every use.

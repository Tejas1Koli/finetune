# Transcript Dataset Processing

This repository stores and processes a corpus of video transcripts. Its maintained code covers transcript extraction, text cleanup, dataset construction, splitting, and validation. Model training code and training notebooks have been removed.

## Data layout

| Path | Purpose |
|---|---|
| `transcripts/` | Raw transcript JSON records with video metadata and caption segments. |
| `clean transcript/` | Normalized transcript text. Files retain a `.json` extension but contain plain UTF-8 text. |
| `clean transcript/k_only/` | Processed text with question turns removed, K speaker labels stripped, and bracketed cues removed. |
| `k_only/` | Existing K-only text corpus. |
| `data/` | Prepared train, validation, and test datasets plus manifests and statistics. |
| `fetcher/` | A conservative, resumable transcript fetcher; local transcript data and operational files are excluded from Git. |
| `scripts/extract_k_only.py` | Produces K-only text files from `clean transcript/`. |
| `scripts/build_k_only_dataset.py` | Builds deterministic JSONL splits from plain-text K-only files. |
| `scripts/prepare_dataset.py` | Normalizes raw transcript records, chunks and splits documents, and writes JSONL dataset variants. |
| `scripts/validate_k_only_dataset.py` | Read-only checks for JSONL rows, word limits, manifest counts, and split leakage. |
| `docs/DATA_PIPELINE.md` | Details on transcript formats and dataset-processing stages. |
| `docs/DATASET_CARD.md` | Source, processing, intended use, and limitations. |
| `docs/DATASET_STATS.md` | Aggregate corpus counts and validation results. |
| `examples/synthetic_k_only.jsonl` | Synthetic schema example; contains no source transcript text. |

## Requirements

The Python scripts use the standard library and require Python 3.10 or later.

## Process the data

Extract K-only transcript text:

```bash
python scripts/extract_k_only.py
```

Build the K-only JSONL dataset from the existing root `k_only/` directory:

```bash
python scripts/build_k_only_dataset.py --input k_only --out data/k_only_completion
python scripts/validate_k_only_dataset.py data/k_only_completion
```

The extractor writes to `clean transcript/k_only/`; pass that directory with `--input` if you want to build from its output. The builder overwrites generated files in its selected output directory, but does not modify source transcripts. Use a temporary `--out` directory to preview a rebuild.

Build the separate full/manual completion and chat variants directly from raw transcript records:

```bash
python scripts/prepare_dataset.py --input transcripts --out /tmp/transcript_variants --seed 42
```

The full source corpus and generated datasets are excluded from Git. The dataset card, aggregate report, sample, and processing scripts are included; see [Dataset Card](docs/DATASET_CARD.md) and [Dataset Statistics](docs/DATASET_STATS.md).

## Data notes

The `.json` suffix is used for both structured raw transcript records and plain-text processed transcripts. Check the file contents before loading a file as JSON. Dataset split files use JSON Lines, with one JSON object per line.

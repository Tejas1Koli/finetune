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
| `scripts/extract_k_only.py` | Produces K-only text files from `clean transcript/`. |
| `scripts/prepare_dataset.py` | Normalizes raw transcript records, chunks and splits documents, and writes JSONL dataset variants. |
| `k_only_pretraining.ipynb` | Data-only notebook for preparing and validating a K-only JSONL dataset. |
| `docs/DATA_PIPELINE.md` | Details on transcript formats and dataset-processing stages. |

## Requirements

The Python scripts use the standard library and require Python 3.10 or later. Jupyter is needed only to work interactively with the notebook.

## Process the data

Extract K-only transcript text:

```bash
python scripts/extract_k_only.py
```

Build dataset variants directly from the raw transcript records:

```bash
python scripts/prepare_dataset.py --input transcripts --out data --seed 42
```

The dataset-preparation notebook provides a separate workflow for normalizing the existing K-only text files, splitting by source document, writing JSONL, and validating that source documents do not cross splits.

## Data notes

The `.json` suffix is used for both structured raw transcript records and plain-text processed transcripts. Check the file contents before loading a file as JSON. Dataset split files use JSON Lines, with one JSON object per line.

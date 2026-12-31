# Transcript Dataset Processing

This repository contains a resumable caption fetcher and tools for transcript cleanup, dataset construction, splitting, and validation. A bounded MLX-LM fine-tuning smoke test is available; older training notebooks are not part of this workflow.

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
| `finetuning/smoke_test.py` | Runs a token- and time-bounded MLX-LM LoRA fine-tuning smoke test. |
| `docs/DATA_PIPELINE.md` | Details on transcript formats and dataset-processing stages. |
| `docs/DATASET_CARD.md` | Source, processing, intended use, and limitations. |
| `docs/DATASET_STATS.md` | Aggregate corpus counts and validation results. |
| `docs/MLX_FINETUNING_SMOKE_TEST.md` | Requirements, commands, limits, and outputs for MLX-LM fine-tuning. |
| `examples/synthetic_k_only.jsonl` | Synthetic schema example; contains no source transcript text. |

## Requirements

The dataset preparation and validation scripts use the standard library and
require Python 3.10 or later. The MLX-LM fine-tuning script requires MLX and
MLX-LM on Apple Silicon; see its documentation for details.

## Fine-tune a continuation model

The MLX-LM smoke test uses the prepared `data/k_only_200k/` splits and the
cached `mlx-community/SmolLM-360M-4bit` model. It caps training at 50,000 tokens
and the training-plus-evaluation command at 5 minutes. It reports adapted-model
test loss/perplexity on a small held-out sample. Run:

```bash
python3 finetuning/smoke_test.py
```

See [MLX-LM smoke-test documentation](docs/MLX_FINETUNING_SMOKE_TEST.md) for
settings, output files, and limitations.

## Fetch captions

The optional fetcher uses `youtube-transcript-api` directly. Its environment and output live inside `fetcher/`:

```bash
cd fetcher
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local-only `fetcher/video_list.txt` with one `video_id|title` per line, then run:

```bash
python fetch_transcripts.py
```

It skips IDs that already have a saved transcript or a no-captions marker. New records go to `fetcher/transcripts/`; the script stops on a service block and probes periodically before resuming. The video list, fetched transcripts, state files, logs, and virtual environment are excluded from Git. Follow YouTube and library terms and respect service rate limits.

To build completion/chat variants directly from those fetched records, run from the repository root and write to a temporary output directory:

```bash
python scripts/prepare_dataset.py --input fetcher/transcripts --out /tmp/transcript_variants --seed 42
```

## Process the K-only data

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

The full source corpus and generated datasets are excluded from Git. The dataset card, aggregate report, sample, and processing scripts are included; see [Dataset Card](docs/DATASET_CARD.md) and [Dataset Statistics](docs/DATASET_STATS.md).

## Data notes

The `.json` suffix is used for both structured raw transcript records and plain-text processed transcripts. Check the file contents before loading a file as JSON. Dataset split files use JSON Lines, with one JSON object per line.

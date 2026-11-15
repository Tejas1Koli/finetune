# finetune — continued pretraining of Qwen2.5-1.5B on Krishnamurti talk transcripts

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/mlx-Apple%20Silicon-000000.svg)](https://github.com/ml-explore/mlx)
[![PyTorch](https://img.shields.io/badge/pytorch-2.x-ee4c2c.svg)](https://pytorch.org/)

Goal: take ~1,765 hours of J. Krishnamurti's recorded talks and continue-pretrain a
small instruct model (`Qwen2.5-1.5B-Instruct`) on them, so the model reproduces the
speaker's philosophical **voice** — the way he frames a question, the vocabulary he
uses, the rhythm of his answers — rather than answering as a generic assistant.

Everything is LoRA/QLoRA. The base model is never modified; only adapters are trained
and stored.

---

## Pipeline at a glance

```
transcripts/*.json          1,911 raw YouTube caption dumps (JSON: video_id, title, segments[])
        │
        │  stage 1 — normalise          (script not committed; see "Known gaps")
        ▼
clean transcript/*.json      1,911 plain-text transcripts (still .json extension, UTF-8 text inside)
        │
        │  stage 2 — extract_k_only.py
        ▼
k_only/*.json                1,911 files with question turns removed, speaker labels + [cues] stripped
        │
        │  stage 3 — k_only_pretraining.ipynb (cells 2-7)
        ▼
data/k_only_completion/      train.jsonl 12,010 | valid.jsonl 231 | test.jsonl 121
                             raw-text rows: {"text": "<~700 word chunk>"}
        │
        │  stage 4 — train (MLX / QLoRA / bf16)   →  adapters/<run>/
        ▼
adapters/                    LoRA adapters + config + qualitative evaluations
```

Details for each stage: **[docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md)**
Training recipes for each backend: **[docs/TRAINING.md](docs/TRAINING.md)**

---

## Repository layout

| Path | What it is |
|---|---|
| `transcripts/` | Raw source corpus. 1,911 `.json` files, one per video. |
| `clean transcript/` | Stage-1 output: caption segments joined into plain prose. |
| `k_only/` | Stage-2 output: speaker turns removed — only the answers remain. |
| `data/` | Stage-3 output: MLX/Transformers JSONL datasets. |
| `scripts/` | Standalone pipeline + training utilities. |
| `adapters/` | Trained LoRA adapters, one directory per run. |
| `config/` | Empty — reserved for run configs. |
| `docs/` | This documentation. |
| `k_only_pretraining.ipynb` | **Main notebook.** Data prep + MLX pilot + CUDA QLoRA section. |
| `rtx-train.ipynb` | bf16 LoRA on a 24 GB CUDA box (RTX 3090). |
| `qwen2.5_1.5b_full_finetune.ipynb` | bf16 LoRA with early stopping on an RTX 4500 Pro. |
| `qwen2.5_1.5b_finetune.ipynb` | Beginner / Apple-Silicon friendly LoRA walkthrough. |
| `smol_lm_cpt.ipynb` | MPS smoke test on half the corpus. |

### `data/` contents

| Path | Contents |
|---|---|
| `data/k_only_completion/` | The canonical dataset used by every current run. |
| `data/k_only_completion_half/` | Half-corpus variant (6,005 train rows) used by the MPS smoke test and the SmolLM run. |
| `data/manifest.csv`, `data/stats.json` | Provenance from the **older** `prepare_dataset.py` run (full corpus, both `completions` and `chat` formats). See "Known gaps". |

### `adapters/` contents

| Directory | Backend | Status |
|---|---|---|
| `k_only_pilot/` | MLX, Qwen2.5-1.5B, 100 iters | **Complete.** Checkpoints at 25/50/75/100 + `evaluation.json` + `evaluation_suite.json`. |
| `k_only_resume_check/` | MLX | Resume-from-checkpoint verified (1 extra iteration). |
| `k_only_serious_1p5b/` | MLX, 10,000 iters | **Config only — no weights.** Run never finished; see "Known gaps". |
| `k_only_full_epoch/` | MLX, 1 epoch over 12,010 rows | **Config only — no weights.** |
| `k_only_speed_test/` | MLX, 10 iters | **Config only — no weights.** |
| `qwen2.5-1.5b/` | Transformers PEFT | **Complete.** Full adapter + tokenizer + chat template. |
| `qwen2.5_1.5b_peft_mps_half/` | Transformers PEFT, MPS | **Complete.** 10-step smoke test + `checkpoint-10/` with full optimizer state. |
| `qwen2.5-1.5b-rtx4500-lora/` | Transformers PEFT | **Config only — no weights.** |
| `smol_lm_mlx/` | MLX, SmolLM-360M | **Complete.** 2,252 iters over the half corpus. |
| `smol_lm_cpt/`, `qwen2.5_1.5b_peft/` | — | Empty directories. |

---

## Corpus summary

| Metric | Value |
|---|---|
| Source transcripts | 1,911 |
| Auto-caption (`is_generated: true`) | 1,717 |
| Human transcript (`is_generated: false`) | 194 |
| Languages | `en` 1,872 · `en-GB` 26 · `es` 7 · `ru` 4 · `ta` 1 · `hi` 1 |
| Total runtime | ~1,765 hours |
| K-only documents used | 1,903 (7 too short, 1 duplicate) |
| K-only train rows | 12,010 (~10.38 M tokens) |
| K-only valid / test rows | 231 / 121 |
| Chunk size | 120–700 words (~160–925 tokens), sentence-aware |
| Split granularity | **By source video** — no transcript spans two splits |

---

## Setup

The repo ships a virtualenv at `.venv` (Python 3.14) with `mlx-lm`, `torch`,
`transformers`, `peft`, `datasets`, and `accelerate` already installed.

```bash
source .venv/bin/activate
```

For a fresh machine, install from the manifest:

```bash
pip install -r requirements.txt
```

CUDA boxes additionally need `bitsandbytes` (for the 4-bit NF4 path) and a CUDA-enabled
PyTorch build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install bitsandbytes
```

---

## Running it

### 1. Rebuild the dataset

The K-only dataset is produced by `k_only_pretraining.ipynb`, cells 2 → 7:

1. Configure paths, seed, chunk sizes
2. Normalise text, drop short/duplicate documents
3. Split by source video, write `train/valid/test.jsonl` + `manifest.jsonl` + `stats.json`
4. Validate: every row non-empty, and source hashes **disjoint** across splits
5. Print one sample per split for eyeball review

```bash
# optional: rebuild the older full-corpus variants
python scripts/prepare_dataset.py --input transcripts --out data --seed 42
```

### 2. Train

**Every training path is gated behind an explicit boolean.** Running a notebook
top-to-bottom will not download a model or start a run.

| Backend | How to start |
|---|---|
| MLX (Apple Silicon) | `scripts/run_k_only_llm.sh train` — or set `RUN_PILOT = True` in `k_only_pretraining.ipynb` |
| MLX, 100-iter pilot | `scripts/run_k_only_llm.sh train` with the pilot config, or notebook cell 9 |
| CUDA QLoRA (4-bit, ~16 GB) | `python scripts/train_k_only_cuda.py` — or set `RUN_CUDA_TRAIN = True` (notebook cell 26) |
| CUDA bf16 (24 GB) | `rtx-train.ipynb` → set `RUN_TRAIN = True` (cell 6) |
| CUDA bf16 + early stop (RTX 4500 Pro) | `qwen2.5_1.5b_full_finetune.ipynb` → set `RUN_TRAIN = True` (cell 4) |
| MPS smoke test | `smol_lm_cpt.ipynb` → `MAX_STEPS = 10` |

### 3. Compare base vs adapted

```bash
scripts/run_k_only_llm.sh eval          # MLX: base vs adapter on one prompt
scripts/run_k_only_llm.sh test-base      # base only
scripts/run_k_only_llm.sh test-adapted   # adapter only
scripts/run_k_only_llm.sh resume         # 1 extra iteration from a saved checkpoint
```

`k_only_pretraining.ipynb` cell 13 runs a 5-prompt qualitative suite and writes
`adapters/k_only_pilot/evaluation_suite.json`.

---

## Results so far

Only the small runs have completed. The full 10,000-iteration runs are configured but
have not been executed.

### MLX pilot — 100 iterations (the only completed 1.5B run)

`adapters/k_only_pilot/evaluation.json`, prompt: *"Continue this reflection in the same
philosophical voice: Attention is not concentration; it is seeing without choice."*

**Base model**
> Attention, in its essence, is not merely the act of focusing the mind, but a profound
> transformation of consciousness. It is a moment of clarity, where the mind is not just
> directed towards a specific object or task, but where the observer is no longer the
> object of observation. Attention is not a destination, but a

**Adapted model**
> Attention, in its essence, is not merely the act of focusing the mind, but a profound
> transformation of consciousness. It is a state where the observer is not merely
> observing, but seeing without the need for selection or judgment. This is a reflection
> of the philosophical concept of 'seeing without choice,' which suggests that true
> perception

The adapted run drops the generic assistant framing ("You have captured a profound
insight into...", "This reflection highlights...") and stays inside the philosophical
register instead. `evaluation_suite.json` shows the same shift across five prompts.

### MPS smoke test — 10 steps

`adapters/qwen2.5_1.5b_peft_mps_half/`

| Metric | Value |
|---|---|
| Train loss | 3.0340 |
| Eval loss (step 10) | 3.1298 |
| Train runtime | 2,397 s (~40 min) for 10 steps |
| Throughput | 0.033 samples/s, 0.004 steps/s |

Roughly 4 minutes per optimiser step on MPS with effective batch 8 — this is the reason
the real runs target CUDA.

---

## Model & configuration reference

### Base model

`Qwen/Qwen2.5-1.5B-Instruct` (Transformers) or
`mlx-community/Qwen2.5-1.5B-Instruct-4bit` (MLX). The MLX community checkpoint cannot
be loaded by Transformers directly, so the CUDA paths use the official HF repo ID
instead.

### LoRA settings by run

| Run | Rank / α / dropout | Layers | Targets |
|---|---|---|---|
| MLX pilot & serious run | 8 / 20 / 0 (MLX defaults) | 4 (pilot) / 16 (serious) | — |
| CUDA QLoRA (`train_k_only_cuda.py`) | 16 / 32 / 0.05 | first 16 | q,k,v,o,gate,up,down |
| CUDA bf16 (`rtx-train.ipynb`) | 16 / 32 / 0.05 | all 28 | q,k,v,o,gate,up,down |
| RTX 4500 Pro | 16 / 32 / 0.05 | all (`num_hidden_layers`) | q,k,v,o,gate,up,down |
| Beginner / MPS | 16 / 32 / 0.05 (8 / 16 on the beginner notebook) | 16 (all on the beginner notebook) | q,k,v,o,gate,up,down |

### Optimiser settings by run

| Run | Precision | Optimiser | LR | Schedule | Batch (micro × accum) | Max steps | Seq len |
|---|---|---|---|---|---|---|---|
| MLX pilot | 4-bit | Adam | 1e-5 | default | 1 × 1 = 1 | 100 | 1,024 |
| MLX serious | 4-bit | Adam | 1e-5 | default | 2 × 4 = 8 | 10,000 | 2,048 |
| CUDA QLoRA | 4-bit NF4 | `paged_adamw_8bit` | 1e-5 | cosine, 3% warmup | 2 × 4 = 8 | 10,000 | 2,048 |
| CUDA bf16 (3090) | bf16 | `adamw_torch_fused` | 1e-5 | cosine, 3% warmup | 8 × 1 = 8 | 10,000 | 2,048 |
| RTX 4500 Pro | bf16 | `adamw_torch_fused` | 1e-4 | cosine, 3% warmup | VRAM-adaptive | 3 epochs | 1,024 |
| Beginner / MPS | fp16 (MPS) / bf16 (CUDA) | `adamw_torch` | 2e-5 / 1e-5 | cosine | 1 × 8 = 8 | 1,500 / 10 | 1,024 |

`max_grad_norm=1.0` and `weight_decay=0.01` on the Transformers paths; gradient
checkpointing is enabled everywhere.

---

## Known gaps

Things a new reader will trip over. Each is a real inconsistency in the repo, not a
documentation gap.

1. **Stage 1 has no committed script.** `transcripts/*.json` → `clean transcript/`
   was produced by an ad-hoc script that was never saved. `scripts/prepare_dataset.py`
   does the equivalent work but writes a different set of outputs (`completions_*` /
   `chat_*` variant directories) and reads `transcripts/` directly. Re-running it will
   not reproduce `clean transcript/` or `k_only/`.

2. **`scripts/extract_k_only.py` writes to the wrong place.** Its `OUTPUT` constant is
   `clean transcript/k_only/`, but the committed corpus lives at the repo root
   `k_only/`. The script needs `SOURCE.parent / "k_only"` to match what is on disk.

3. **`data/stats.json` and `data/manifest.csv` are stale.** They were written by an
   earlier revision of `prepare_dataset.py` (schema: `total_words`, `splits`,
   `datasets` → `completions`/`chat`). The current script writes a different schema
   (`videos_manual`, `variants` → `completions_full`/`completions_manual`/`chat_full`/
   `chat_manual`). The `data/completions_*` and `data/chat_*` directories those stats
   describe are gone.

4. **The "serious" MLX run produced no weights.** `adapters/k_only_serious_1p5b/`
   contains only `adapter_config.json` and `pilot_config.json`. The 10,000-iteration
   checkpoint `00010000_adapters.safetensors` that both `k_only_pretraining.ipynb`
   (cell 12) and `scripts/run_k_only_llm.sh resume` point at **does not exist**, so
   both resume paths will fail as written. (Checkpoint resume *was* verified — but
   against `adapters/k_only_pilot/0000100_adapters.safetensors`, which is what
   `adapters/k_only_resume_check/adapter_config.json` records.)

5. **`adapters/qwen2.5-1.5b-rtx4500-lora/run_config.json` was written by the wrong
   notebook.** It records `"device": "mps"`, `batch_size: 1`, `grad_accum: 16`,
   `vram_gb: 0.0` — but the notebook that owns that directory
   (`qwen2.5_1.5b_full_finetune.ipynb`) hard-requires CUDA and picks
   `16×1 / 8×2 / 4×4` by VRAM. The file is stale from an earlier MPS run.

6. **Markdown headings in `k_only_pretraining.ipynb` are offset by one cell.** In the
   CUDA section the headings (cells 17, 19, 21, 23, 25) render *after* the code they
   describe (cells 16, 18, 20, 22, 24). Same in the MLX section, where
   "## Evaluation and checkpoint resume" (cell 14) appears after the evaluation code
   (cells 12–13).

7. **Effective-batch comment is wrong** in `qwen2.5_1.5b_finetune.ipynb`: the comment
   reads "effective batch size = 4" but the configuration is `batch_size 1 ×
   grad_accumulation_steps 8` = **8**.

8. **Not a git repository.** No `.gitignore`, `requirements.txt`, `LICENSE`, or CI
   exist. `requirements.txt` and `.gitignore` have been added as part of this
   documentation pass; the repo still needs `git init` if version control is wanted.
   The transcript corpus is ~1,900 files per stage and the adapters are large binaries
   — both should be excluded from commits.

9. **The corpus contains non-English transcripts** (7 Spanish, 4 Russian, 1 Tamil,
   1 Hindi) that were never filtered out of `k_only/`. `prepare_dataset.py` filters by
   `--languages en,en-GB`; the notebook pipeline (stage 3) does not.

---

## Design conventions worth preserving

- **Nothing trains unless you flip a flag.** `RUN_TRAIN`, `RUN_PILOT`, `RUN_EVAL`,
  `RUN_MODEL_CHECK`, `RUN_CUDA_TRAIN`, `RUN_RESUME_CHECK` all default to `False`.
  Keep it that way — these notebooks download multi-GB models.
- **Splits are by source video, never by chunk.** Both the notebook validator and
  `prepare_dataset.py` shuffle *documents*, not chunks, and the notebook asserts that
  source SHA-256 hashes are disjoint across train/valid/test.
- **Determinism.** Seed 42 everywhere; the notebook writes `seed` into
  `pilot_config.json` so a run can be reproduced.
- **Provenance lives outside the training rows.** `manifest.jsonl` maps every chunk
  back to its source file, SHA-256, and chunk index, keeping the JSONL rows minimal
  for the trainer.
- **Base vs adapted is compared with the adapter toggled off**, not with two separate
  model loads — `model.disable_adapter()` in the Transformers paths, `--adapter-path`
  in the MLX path.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Citation

If you use this pipeline or the resulting adapters, please cite the source talks
(J. Krishnamurti, public talks on YouTube) and note that the transcripts are
auto-captioned and therefore noisy.


# finetune

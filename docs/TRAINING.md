# Training recipes

Five training paths exist, targeting three hardware classes. All use LoRA — the base
model is never modified.

| Path | Hardware | Precision | Script / notebook |
|---|---|---|---|
| MLX pilot | Apple Silicon | 4-bit | `k_only_pretraining.ipynb` cells 9–13 |
| MLX serious | Apple Silicon | 4-bit | `scripts/run_k_only_llm.sh` |
| CUDA QLoRA | ~16 GB CUDA | 4-bit NF4 | `scripts/train_k_only_cuda.py` + notebook cells 24–27 |
| CUDA bf16 | 24 GB CUDA (3090) | bf16 | `rtx-train.ipynb` |
| CUDA bf16 + early stop | RTX 4500 Pro | bf16 | `qwen2.5_1.5b_full_finetune.ipynb` |
| MPS smoke test | Apple Silicon | fp16 | `smol_lm_cpt.ipynb` |

---

## The "guard" convention

Every path is gated on an explicit boolean that defaults to `False`:

| Flag | Notebook / script | Effect |
|---|---|---|
| `RUN_MODEL_CHECK` | `k_only_pretraining.ipynb` cell 9 | 8-token generation smoke test |
| `RUN_PILOT` | cell 9 | MLX training run |
| `RUN_EVAL` | cell 12 | Base vs adapted comparison |
| `RUN_RESUME_CHECK` | cell 12 | 1-iteration resume from a checkpoint |
| `RUN_CUDA_TRAIN` | cell 26 | CUDA QLoRA training |
| `RUN_TRAIN` | `rtx-train.ipynb` cell 6 | bf16 training |
| `RUN_EVAL` | `rtx-train.ipynb` cell 6 | Base vs adapted comparison |

The scripts print an explicit message when the guard is closed, e.g. *"No model
download or training started. Set RUN_MODEL_CHECK or RUN_PILOT = True deliberately."*

**Keep this convention.** These notebooks download multi-GB checkpoints and will
occupy a GPU; running one top-to-bottom should never start a training run by accident.

---

## MLX — Apple Silicon

### Model

`mlx-community/Qwen2.5-1.5B-Instruct-4bit` (override with `MLX_MODEL_ID`).

### Pilot config (100 iterations) — the only completed 1.5B run

From `adapters/k_only_pilot/pilot_config.json`:

| Setting | Value |
|---|---|
| iters | 100 |
| save_every | 25 |
| steps_per_eval | 200 (MLX default) |
| max_seq_length | 1,024 |
| batch_size | 1 |
| grad_accumulation_steps | 1 (MLX default) → effective batch **1** |
| learning_rate | 1e-5 |
| num_layers | 4 |
| seed | 0 (MLX default — *not* the dataset seed 42) |
| LoRA rank / scale / dropout | 8 / 20 / 0 (MLX defaults) |

Artifacts: `0000025`, `0000050`, `0000075`, `0000100` checkpoint files plus the final
`adapters.safetensors`, `evaluation.json`, `evaluation_suite.json`.

### Serious config (10,000 iterations) — configured, never run

From `k_only_pretraining.ipynb` cell 9 and `scripts/run_k_only_llm.sh`:

| Setting | Value |
|---|---|
| iters | 10,000 |
| save_every | 500 |
| steps_per_eval | 250 |
| max_seq_length | 2,048 |
| batch_size | 2 |
| grad_accumulation_steps | 4 (effective 8) |
| learning_rate | 1e-5 |
| num_layers | 16 |
| output | `adapters/k_only_serious_1p5b` |

> `adapters/k_only_serious_1p5b/` holds only `adapter_config.json` and
> `pilot_config.json` — no weights. The run did not complete.

### Commands

```bash
scripts/run_k_only_llm.sh train          # 10,000 iters → adapters/k_only_serious_1p5b
scripts/run_k_only_llm.sh quick-train    # 1,500 minibatches (~25% of train rows)
scripts/run_k_only_llm.sh eval           # base vs adapter
scripts/run_k_only_llm.sh test-base
scripts/run_k_only_llm.sh test-adapted
scripts/run_k_only_llm.sh resume         # 1 extra iter from 00010000_adapters.safetensors
```

`quick-train` is a shorter run for the 12,010-row training set. MLX counts each
minibatch as an iteration, so batch size 2 and 1,500 iterations process about 3,000
rows (roughly 25% of the data). Gradient accumulation 4 updates the optimizer once
per four minibatches; it does not increase the number of rows processed. A full pass
is about 6,005 iterations with this batch size. The run saves to a separate adapter
directory so it does not overwrite the serious run.

A custom prompt can be passed as the second argument:

```bash
scripts/run_k_only_llm.sh eval "Continue this reflection on fear: Fear begins when the mind tries to protect itself."
```

### Resume

`--resume-adapter-file` restarts from a saved adapter:

```bash
python -m mlx_lm lora --model "$MODEL_ID" --data "$DATA_DIR" --train --iters 1 \
  --resume-adapter-file adapters/k_only_pilot/0000100_adapters.safetensors \
  --adapter-path adapters/k_only_resume_check
```

Verified working — `adapters/k_only_resume_check/` contains `0000001_adapters.safetensors`,
and its `adapter_config.json` records
`"resume_adapter_file": "adapters/k_only_pilot/0000100_adapters.safetensors"`.

However, `scripts/run_k_only_llm.sh resume` currently points at
`adapters/k_only_serious_1p5b/00010000_adapters.safetensors`, which **does not exist**
(the serious run produced no weights). The script's `resume` target will fail as
written — repoint it at the pilot checkpoint to reproduce the verified run.

---

## CUDA QLoRA — ~16 GB VRAM

`scripts/train_k_only_cuda.py` (and the equivalent notebook cells 24–27).

### Model

`Qwen/Qwen2.5-1.5B-Instruct` (override with `K_ONLY_MODEL_ID`).

The MLX community checkpoint **cannot** be loaded by Transformers, so the CUDA path
uses the official HF repo instead. The two are different quantisations of the same
weights, but not identical files.

### Quantisation

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

`prepare_model_for_kbit_training()` then freezes the base and casts the norm /
embedding layers to fp32 for stability.

### LoRA

```python
LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    layers_to_transform=list(range(16)),
)
```

16 of Qwen2.5-1.5B's 28 layers are adapted — the MLX serious run uses the same depth.

### Training arguments

| Argument | Value |
|---|---|
| `max_steps` | 10,000 |
| `per_device_train_batch_size` | 2 |
| `per_device_eval_batch_size` | 2 |
| `gradient_accumulation_steps` | 4 → effective 8 |
| `learning_rate` | 1e-5 |
| `lr_scheduler_type` | cosine |
| `warmup_ratio` | 0.03 |
| `weight_decay` | 0.01 |
| `logging_steps` | 25 |
| `eval_steps` | 250 |
| `save_steps` | 500 |
| `save_total_limit` | 3 |
| `fp16` / `bf16` | True / False |
| `gradient_checkpointing` | True |
| `optim` | `paged_adamw_8bit` |
| `seed` / `data_seed` | 42 / 42 |

`eval_strategy` vs `evaluation_strategy` is switched on the `transformers` version
(`>= 4.41.0` uses the new name).

### Environment overrides

| Variable | Default |
|---|---|
| `K_ONLY_MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `K_ONLY_DATA_DIR` | `data/k_only_completion` |
| `K_ONLY_OUTPUT_DIR` | `adapters/k_only_cuda_1p5b` |
| `K_ONLY_RESUME_CHECKPOINT` | unset — no resume |

### Run

```bash
python scripts/train_k_only_cuda.py
```

Requires `bitsandbytes`. `adapters/k_only_cuda_1p5b/` **does not exist** — this path
has never been run.

---

## CUDA bf16 — RTX 3090, 24 GB

`rtx-train.ipynb`. Designed for a remote box with a large volume mount and a small
root disk.

### Model

`Qwen/Qwen2.5-1.5B-Instruct`, `torch_dtype=bfloat16`, `attn_implementation="sdpa"`.
**Not quantised** — the full bf16 base sits in VRAM, which is what 24 GB buys.

### Hardware adaptation

The notebook sizes itself to the GPU it finds:

```python
if VRAM_GB < 20:
    print("Warning: less than 20 GB detected — drop BATCH_SIZE to 4 and set GRAD_ACCUMULATION = 2.")
```

### Configuration (cell 6)

| Setting | Value |
|---|---|
| `MAX_SEQ_LENGTH` | 2,048 |
| `BATCH_SIZE` | 8 |
| `GRAD_ACCUMULATION` | 1 → effective 8 |
| `LEARNING_RATE` | 1e-5 |
| `MAX_STEPS` | 10,000 (override with `K_ONLY_MAX_STEPS`) |
| `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` | 16 / 32 / 0.05 |
| `LORA_LAYERS` | 28 (all) |
| Optimiser | `adamw_torch_fused` |
| Precision | bf16 |
| Gradient checkpointing | on, `use_reentrant=False` |
| `eval_steps` / `save_steps` | 250 / 500 |
| `save_total_limit` | 2 |
| `load_best_model_at_end` | True, on `eval_loss` |
| `dataloader_num_workers` | 0 (workers need `/tmp` sockets) |
| Output | `adapters/qwen2.5_1.5b_bf16_lora` |

### Path resolution

The notebook hunts for the data directory by walking up from `Path.cwd()`, then from
`__file__`, looking for a directory containing `data/train.jsonl`. `K_ONLY_DATA_DIR`
overrides the search.

> Note: it looks for `data/train.jsonl`, but the canonical dataset is
> `data/k_only_completion/train.jsonl`. The search therefore fails on this repo
> layout and `K_ONLY_DATA_DIR` must be set explicitly.

### Temp-file handling

DataLoader worker sockets and checkpoint shards are redirected to `/workspace/tmp`
when it exists, otherwise `tempfile.gettempdir()`. Override with `K_ONLY_TMP_DIR`.

### Run

Set `RUN_TRAIN = True` in cell 6.

---

## CUDA bf16 + early stopping — RTX 4500 Pro

`qwen2.5_1.5b_full_finetune.ipynb`. The most complete Transformers recipe in the repo:
test split, loss curves, early stopping, and optional merge.

### VRAM-adaptive batching

```python
if VRAM_GB >= 30:        # RTX PRO 4500 Blackwell 32 GB
    BATCH_SIZE, GRAD_ACCUM = 16, 1
elif VRAM_GB >= 20:      # RTX 4500 Ada 24 GB / RTX A4500 20 GB
    BATCH_SIZE, GRAD_ACCUM = 8, 2
else:
    BATCH_SIZE, GRAD_ACCUM = 4, 4
```

Effective batch is 16 across all three tiers.

### Configuration (cell 4)

| Setting | Value |
|---|---|
| `MAX_SEQ_LENGTH` | 1,024 |
| `NUM_EPOCHS` | 3 |
| `LEARNING_RATE` | 1e-4 |
| `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` | 16 / 32 / 0.05 |
| `layers_to_transform` | `range(model.config.num_hidden_layers)` — all layers |
| `EVAL_STEPS` / `SAVE_STEPS` / `LOG_STEPS` | 100 / 100 / 10 |
| `EARLY_STOPPING_PATIENCE` | 3 |
| `max_grad_norm` | 1.0 |
| `weight_decay` | 0.01 |
| Optimiser | `adamw_torch_fused` |
| `train_sampling_strategy` | `group_by_length` |
| `dataloader_num_workers` | 4, `pin_memory=True` |
| `load_best_model_at_end` | True, on `eval_loss` |
| Output | `adapters/qwen2.5-1.5b-rtx4500-lora` |

The notebook writes `run_config.json` next to the adapter recording the full recipe
plus `device` and `vram_gb`.

### Post-training

1. **Loss curves** (cell 16) — matplotlib train/eval loss plot; falls back to printing
   raw points if matplotlib is missing.
2. **Held-out test score** (cell 18) — `trainer.evaluate(eval_dataset=tokenized_test)`
   on the `test.jsonl` split, reported as loss and perplexity.
3. **Base vs fine-tuned samples** (cell 20) — three prompts, adapter toggled off with
   `model.disable_adapter()`.
4. **Optional merge** (cell 22) — `MERGE_ADAPTER = True` writes a standalone merged
   model to `adapters/qwen2.5-1.5b-rtx4500-lora-merged`.

---

## MPS smoke test — Apple Silicon

`smol_lm_cpt.ipynb`.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, `torch_dtype=float16`, device `mps` |
| `MAX_SEQ_LENGTH` | 1,024 |
| `MAX_STEPS` | 10 (smoke test) |
| Batch | 1 × 8 = 8 effective |
| `LEARNING_RATE` | 1e-5, cosine |
| LoRA | r 16, α 32, dropout 0.05, layers 0–15 |
| Train data | half of `data/k_only_completion/train.jsonl` |
| Valid data | `data/k_only_completion_half/valid.jsonl` |
| Output | `adapters/qwen2.5_1.5b_peft_mps_half` |

### Measured result

| Metric | Value |
|---|---|
| Train loss | 3.0340 |
| Eval loss (step 10) | 3.1298 |
| Train runtime | 2,397 s (~40 min) for 10 steps |
| Train samples/s | 0.033 |
| Train steps/s | 0.004 |
| Eval runtime | 1,105 s |

~4 minutes per optimiser step at effective batch 8 — the reason real runs target CUDA.

The notebook also includes explicit MPS memory cleanup between cells:

```python
del model; gc.collect(); torch.mps.empty_cache()
```

`adapters/qwen2.5_1.5b_peft_mps_half/checkpoint-10/` holds a complete resume state:
`optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`,
`training_args.bin`.

---

## Beginner / Apple Silicon walkthrough

`qwen2.5_1.5b_finetune.ipynb` — the simplest path, and the only one that runs on
either CUDA or MPS without modification.

| Setting | Value |
|---|---|
| Device | `cuda` if available, else `mps` |
| Dtype | bf16 (CUDA) / fp16 (MPS) |
| `MAX_SEQ_LENGTH` | 1,024 |
| `TRAIN_SAMPLES` | 6,000 (of 12,010) |
| `MAX_STEPS` | 1,500 |
| `LEARNING_RATE` | 2e-5 |
| LoRA | r 8, α 16, dropout 0.05, **all** layers |
| Batch | 1 × 8 = 8 effective |
| Scheduler | cosine, 2 warmup steps |
| `save_strategy` | `"no"` — saved once at the end |
| Output | `adapters/qwen2.5-1.5b` |

> The code comment reads "effective batch size = 4", but the configuration is
> 1 × 8 = **8**. The comment is wrong.

---

## Base vs adapted comparison

Two idioms are used, both correct — the adapter is toggled rather than a second model
being loaded.

**Transformers** — toggle the adapter off:

```python
with model.disable_adapter():
    base_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
adapted_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
```

**MLX** — pass the adapter explicitly:

```bash
python -m mlx_lm generate --model "$MODEL_ID" --prompt "$PROMPT" --max-tokens 2000 --seed 42
python -m mlx_lm generate --model "$MODEL_ID" --adapter-path "$RUN_DIR" --prompt "$PROMPT" --max-tokens 2000 --seed 42
```

Evaluation prompts used across the repo:

| Prompt | Used in |
|---|---|
| *"Continue this reflection in the same philosophical voice: Attention is not concentration; it is seeing without choice."* | `k_only_pretraining.ipynb` cell 12, `rtx-train.ipynb` cell 15 |
| *"Continue this reflection on fear without giving advice: Fear begins when the mind tries to protect itself."* | evaluation suite |
| *"Continue this reflection on thought and silence: Thought can describe silence, but it cannot create it."* | evaluation suite |
| *"Continue this reflection on relationship: To understand another person, one must first see the image one has created."* | evaluation suite |
| *"Continue this reflection on freedom: Freedom is not choosing between alternatives; it is seeing clearly."* | evaluation suite |
| *"Continue this reflection on meditation: Meditation is not an exercise or a method to achieve a result."* | evaluation suite |
| *"Attention is not concentration; it is"* | `qwen2.5_1.5b_finetune.ipynb`, RTX 4500 Pro notebook |
| *"What is the nature of fear?"* / *"Can the mind be free of the known?"* | RTX 4500 Pro notebook |
| *"what is awareness"* | `smol_lm_cpt.ipynb` |

---

## Choosing a configuration

| Goal | Use |
|---|---|
| Quickest signal that the pipeline works | `smol_lm_cpt.ipynb` (10 steps, MPS) |
| Small but real 1.5B adapter, already done | `adapters/k_only_pilot` |
| Best quality per unit of wall-clock on a Mac | MLX serious config, 10,000 iters |
| Training on a rented GPU with ≤ 16 GB | `scripts/train_k_only_cuda.py` |
| Training on a 24 GB card with the full bf16 base | `rtx-train.ipynb` |
| Best-in-class recipe with early stopping + test score | `qwen2.5_1.5b_full_finetune.ipynb` |
| Serving a single standalone model (no adapter) | Merge via `MERGE_ADAPTER = True` |

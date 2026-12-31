# MLX-LM fine-tuning smoke test

`finetuning/smoke_test.py` is the bounded Apple Silicon training entry point for
the prepared continuation dataset in `data/k_only_200k/`. It uses MLX-LM LoRA
fine-tuning and does not change the base model.

## Requirements

- Apple Silicon Mac with MLX and MLX-LM installed.
- The default model weights and tokenizer for `mlx-community/SmolLM-360M-4bit`
  present in the local Hugging Face cache. The script does not download model
  files; it can use a cached snapshot even if non-model metadata is absent.
- `train.jsonl`, `valid.jsonl`, and `test.jsonl` in `data/k_only_200k/`, each
  containing JSONL objects with a non-empty `text` field.

## Run

```bash
python3 finetuning/smoke_test.py
```

The output is written to `adapters/k_only_smoke_smol-360m_basic/`. If that path
already exists, choose another `OUTPUT` in the script to avoid overwriting it.

## Smoke-test limits and settings

- Model: cached `mlx-community/SmolLM-360M-4bit` base checkpoint.
- Objective: causal language-model continuation on the raw `text` examples; no
  instruction or chat formatting is added.
- Fine-tuning: LoRA on the last 4 layers, batch size 1, learning rate `1e-5`,
  sequence length at most 512 tokens, seed 42.
- Training data: at most 50,000 effective tokens, including the EOS token and
  accounting for MLX-LM's 512-token sequence truncation. Training is limited to
  `floor(token_limit / 512)` steps (97 at the default limit), so cycling through
  the data cannot exceed the token ceiling. The actual number of non-padding
  tokens is usually lower.
- Wall clock: training and test evaluation run in one subprocess with a 300
  second timeout. Adapters are checkpointed every 5 steps, so a timeout may
  leave the latest checkpoint rather than a normally completed final adapter.
- Evaluation: MLX-LM reports adapted-model test loss/perplexity on up to 2,000
  tokens from the test split; validation uses up to 2,000 tokens. This small
  sample is only a pipeline smoke test, not a reliable quality evaluation.

The script writes capped temporary JSONL files, then removes them when it exits.
MLX-LM prints training, validation, and test metrics to the terminal. The
adapter and periodic checkpoints are saved under the output directory.

For a real quality evaluation, train for longer and compare base and adapted
models on the full untouched test split, while reviewing generated continuations
for coherence, style, repetition, and memorization.

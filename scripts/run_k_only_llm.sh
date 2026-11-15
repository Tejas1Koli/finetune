#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
MODEL_ID="${MLX_MODEL_ID:-mlx-community/Qwen2.5-1.5B-Instruct-4bit}"
DATA_DIR="$ROOT/data/k_only_completion"
RUN_DIR="$ROOT/adapters/k_only_serious_1p5b"
PROMPT="${2:-Continue this reflection in the same philosophical voice: Attention is not concentration; it is seeing without choice.}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment not found: $PYTHON" >&2
  exit 1
fi

case "${1:-test-adapted}" in
  test-base)
    "$PYTHON" -m mlx_lm generate \
      --model "$MODEL_ID" \
      --prompt "$PROMPT" \
      --max-tokens 2000 \
      --seed 42
    ;;

  test-adapted)
    "$PYTHON" -m mlx_lm generate \
      --model "$MODEL_ID" \
      --adapter-path "$RUN_DIR" \
      --prompt "$PROMPT" \
      --max-tokens 2000 \
      --seed 42
    ;;

  train)
    "$PYTHON" -m mlx_lm lora \
      --model "$MODEL_ID" \
      --data "$DATA_DIR" \
      --train \
      --iters 10000 \
      --batch-size 2 \
      --grad-accumulation-steps 4 \
      --learning-rate 1e-5 \
      --max-seq-length 2048 \
      --num-layers 16 \
      --steps-per-eval 250 \
      --save-every 500 \
      --adapter-path "$RUN_DIR"
    ;;

  eval)
    echo "--- BASE MODEL ---"
    "$0" test-base "$PROMPT"
    echo
    echo "--- ADAPTED MODEL ---"
    "$0" test-adapted "$PROMPT"
    ;;

  resume)
    "$PYTHON" -m mlx_lm lora \
      --model "$MODEL_ID" \
      --data "$DATA_DIR" \
      --train \
      --iters 1 \
      --batch-size 2 \
      --grad-accumulation-steps 4 \
      --learning-rate 1e-5 \
      --max-seq-length 2048 \
      --num-layers 16 \
      --save-every 1 \
      --resume-adapter-file "$RUN_DIR/00010000_adapters.safetensors" \
      --adapter-path "$ROOT/adapters/k_only_resume_check"
    ;;

  *)
    echo "Usage: $0 {test-base|test-adapted|train|eval|resume} [prompt]" >&2
    exit 2
    ;;
esac

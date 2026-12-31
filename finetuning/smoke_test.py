"""Small MLX-LM LoRA fine-tuning and evaluation run."""

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cache = Path.home() / ".cache/huggingface/hub/models--mlx-community--SmolLM-360M-4bit"
model = cache / "snapshots" / (cache / "refs/main").read_text().strip()

subprocess.run(
    [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", str(model),
        "--data", str(root / "data/k_only_200k"),
        "--train", "--test",
        "--fine-tune-type", "lora",
        "--num-layers", "4",
        "--batch-size", "1",
        "--iters", "97",  # 97 steps × 512 tokens stays below 50k.
        "--max-seq-length", "512",
        "--learning-rate", "1e-5",
        "--save-every", "5",
        "--test-batches", "-1",
        "--val-batches", "-1",
        "--adapter-path", str(root / "adapters/k_only_smoke_smol-360m_minimal"),
    ],
    cwd=root,
    timeout=300,
    check=True,
)

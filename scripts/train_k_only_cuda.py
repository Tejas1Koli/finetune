#!/usr/bin/env python3
"""Train the 1.5B Qwen model on the prepared K-only corpus with CUDA QLoRA.

This script is intentionally not executed by the notebook workflow. It mirrors the
serious MLX configuration for a 16 GB CUDA GPU:

- Qwen 1.5B Instruct from Hugging Face, loaded in 4-bit NF4 mode
- raw-text causal language-model training on data/k_only_completion
- sequence length 2048
- per-device batch size 2 with gradient accumulation 4
- 16 LoRA layers, 10,000 optimizer steps
- evaluation every 250 steps and checkpoints every 500 steps

The MLX community checkpoint cannot be loaded by Transformers directly. Use the
matching Hugging Face model ID below or override it with K_ONLY_MODEL_ID.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    """Validate the CUDA environment, configure QLoRA, and train or resume."""
    try:
        import torch
        from packaging import version
        import transformers
        from datasets import load_dataset
        from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        print(
            "Missing CUDA training dependency. Install with:\n"
            "  pip install torch transformers datasets peft bitsandbytes accelerate\n"
            f"Import error: {exc}",
            file=sys.stderr,
        )
        return 1

    if not torch.cuda.is_available():
        print("CUDA is not available. This script must run on a CUDA machine.", file=sys.stderr)
        return 1

    root = Path(__file__).resolve().parents[1]
    model_id = os.environ.get("K_ONLY_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
    data_dir = Path(os.environ.get("K_ONLY_DATA_DIR", str(root / "data" / "k_only_completion")))
    output_dir = Path(
        os.environ.get("K_ONLY_OUTPUT_DIR", str(root / "adapters" / "k_only_cuda_1p5b"))
    )
    resume_checkpoint = os.environ.get("K_ONLY_RESUME_CHECKPOINT")

    train_file = data_dir / "train.jsonl"
    valid_file = data_dir / "valid.jsonl"
    if not train_file.exists() or not valid_file.exists():
        print(f"Expected train/valid JSONL files in {data_dir}", file=sys.stderr)
        return 1

    device_properties = torch.cuda.get_device_properties(0)
    vram_gb = device_properties.total_memory / (1024**3)
    print(f"CUDA device: {device_properties.name}")
    print(f"CUDA memory: {vram_gb:.1f} GB")
    if vram_gb < 14.0:
        print("Warning: this configuration targets approximately 16 GB of VRAM.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # The official HF model is the Transformers-compatible equivalent of the MLX model family.
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # Target the transformer attention and MLP projections across the requested layers.
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=list(range(16)),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={"train": str(train_file), "validation": str(valid_file)},
    )

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=2048,
            return_attention_mask=True,
        )

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing K-only corpus",
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_kwargs = dict(
        output_dir=str(output_dir),
        max_steps=10000,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        logging_steps=25,
        save_steps=500,
        eval_steps=250,
        save_total_limit=3,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
        data_seed=42,
        remove_unused_columns=False,
    )

    # Transformers renamed this argument; support both recent and older releases.
    if version.parse(transformers.__version__) >= version.parse("4.41.0"):
        training_kwargs["eval_strategy"] = "steps"
    else:
        training_kwargs["evaluation_strategy"] = "steps"

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=collator,
    )

    print(f"Model: {model_id}")
    print(f"Data: {data_dir}")
    print(f"Output: {output_dir}")
    print("Effective batch size: 8")
    print("This script will train only when explicitly launched.")

    trainer.train(resume_from_checkpoint=resume_checkpoint or None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

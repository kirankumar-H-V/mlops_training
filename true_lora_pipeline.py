#!/usr/bin/env python3
"""True LoRA fine-tuning and export pipeline for defect prediction chat data.

Expected dataset format: JSONL where each row contains a `messages` list
with roles: system, user, assistant.

Examples:
  Train adapters:
    python true_lora_pipeline.py train --base-model meta-llama/Llama-2-7b-hf

  Merge adapters into a full model:
    python true_lora_pipeline.py merge

  Convert merged model to GGUF (requires llama.cpp):
    python true_lora_pipeline.py gguf --llama-cpp-dir C:/tools/llama.cpp

  Create Ollama model from GGUF:
    python true_lora_pipeline.py ollama --create
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

SYSTEM_PROMPT = (
    "You are a manufacturing quality assistant. "
    "Given defect attributes, predict both targets as strict JSON with keys "
    "severity and repair_cost. Return only JSON."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA train/export pipeline for severity + repair cost.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train a LoRA adapter.")
    train.add_argument("--base-model", required=True, help="HF base model id or local path.")
    train.add_argument("--train-jsonl", default="ollama_finetune/train.jsonl")
    train.add_argument("--valid-jsonl", default="ollama_finetune/valid.jsonl")
    train.add_argument("--output-dir", default="lora_output")
    train.add_argument("--max-length", type=int, default=1024)
    train.add_argument("--num-epochs", type=float, default=2.0)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--grad-accum", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--warmup-ratio", type=float, default=0.03)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--lora-r", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--seed", type=int, default=42)

    merge = sub.add_parser("merge", help="Merge LoRA adapter into full model.")
    merge.add_argument("--base-model", required=True, help="HF base model id or local path.")
    merge.add_argument("--adapter-dir", default="lora_output/adapter")
    merge.add_argument("--merged-dir", default="lora_output/merged")

    gguf = sub.add_parser("gguf", help="Convert merged HF model to GGUF using llama.cpp.")
    gguf.add_argument("--merged-dir", default="lora_output/merged")
    gguf.add_argument("--llama-cpp-dir", required=True)
    gguf.add_argument("--gguf-out", default="lora_output/defects-lora.gguf")
    gguf.add_argument(
        "--outtype",
        default="q8_0",
        choices=["f16", "bf16", "q8_0", "q6_k", "q5_k_m", "q4_k_m"],
    )

    ollama = sub.add_parser("ollama", help="Create Ollama model from GGUF.")
    ollama.add_argument("--gguf-path", default="lora_output/defects-lora.gguf")
    ollama.add_argument("--model-name", default="defects-llama2-lora")
    ollama.add_argument("--modelfile", default="lora_output/Modelfile")
    ollama.add_argument("--create", action="store_true")

    return parser.parse_args()


def format_messages(messages: List[Dict[str, str]]) -> str:
    lines: List[str] = []
    for m in messages:
        role = str(m.get("role", "user")).strip().lower()
        content = str(m.get("content", "")).strip()
        if role == "system":
            lines.append(f"<|system|>\n{content}")
        elif role == "assistant":
            lines.append(f"<|assistant|>\n{content}")
        else:
            lines.append(f"<|user|>\n{content}")
    lines.append("<|assistant|>")
    return "\n".join(lines)


def preprocess_dataset(tokenizer, train_jsonl: str, valid_jsonl: str, max_length: int):
    from datasets import load_dataset

    data_files = {"train": train_jsonl, "validation": valid_jsonl}
    ds = load_dataset("json", data_files=data_files)

    def _map_fn(batch):
        texts = []
        for msgs in batch["messages"]:
            texts.append(format_messages(msgs))
        tokens = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokens["labels"] = [x[:] for x in tokens["input_ids"]]
        return tokens

    cols = ds["train"].column_names
    tokenized = ds.map(_map_fn, batched=True, remove_columns=cols)
    return tokenized


def infer_target_modules(model) -> List[str]:
    import torch

    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            last = name.split(".")[-1]
            if last in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}:
                names.add(last)
    if names:
        return sorted(names)
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def command_train(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    output_dir = Path(args.output_dir)
    adapter_dir = output_dir / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    target_modules = infer_target_modules(model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = preprocess_dataset(
        tokenizer=tokenizer,
        train_jsonl=args.train_jsonl,
        valid_jsonl=args.valid_jsonl,
        max_length=args.max_length,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=20,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available(),
        bf16=False,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print(f"Saved adapter to: {adapter_dir}")
    return 0


def command_merge(args: argparse.Namespace) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(args.adapter_dir)
    merged_dir = Path(args.merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=False)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    print(f"Saved merged model to: {merged_dir}")
    return 0


def command_gguf(args: argparse.Namespace) -> int:
    llama_cpp_dir = Path(args.llama_cpp_dir)
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise FileNotFoundError(f"Could not find converter script: {converter}")

    merged_dir = Path(args.merged_dir)
    gguf_out = Path(args.gguf_out)
    gguf_out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(converter),
        str(merged_dir),
        "--outfile",
        str(gguf_out),
        "--outtype",
        args.outtype,
    ]
    subprocess.run(cmd, check=True)

    print(f"Saved GGUF to: {gguf_out}")
    return 0


def command_ollama(args: argparse.Namespace) -> int:
    gguf_path = Path(args.gguf_path).resolve()
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    modelfile = Path(args.modelfile)
    modelfile.parent.mkdir(parents=True, exist_ok=True)

    content = "\n".join(
        [
            f"FROM {gguf_path.as_posix()}",
            f'SYSTEM """{SYSTEM_PROMPT}"""',
            "PARAMETER temperature 0.1",
            "PARAMETER top_p 0.9",
            "PARAMETER num_ctx 4096",
            "",
        ]
    )
    modelfile.write_text(content, encoding="utf-8")

    print(f"Wrote Modelfile: {modelfile}")
    print(f"Model name: {args.model_name}")

    if args.create:
        if shutil.which("ollama") is None:
            raise RuntimeError("Ollama CLI not found in PATH.")
        cmd = ["ollama", "create", args.model_name, "-f", str(modelfile)]
        subprocess.run(cmd, check=True)
        print(f"Created Ollama model: {args.model_name}")
    else:
        print("Skipped ollama create. Re-run with --create to register the model.")

    return 0


def main() -> int:
    args = parse_args()
    if args.command == "train":
        return command_train(args)
    if args.command == "merge":
        return command_merge(args)
    if args.command == "gguf":
        return command_gguf(args)
    if args.command == "ollama":
        return command_ollama(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

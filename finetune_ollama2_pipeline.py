#!/usr/bin/env python3
"""Create a practical Ollama fine-tuning package for defect prediction tasks.

This pipeline does three things:
1) Builds supervised chat-style training data (JSONL) from defects_data.csv
   using severity and repair_cost as targets.
2) Creates a Modelfile that adapts llama2 behavior for this domain.
3) Optionally runs `ollama create` to build a custom local model.

Note: Ollama's `create` flow adapts behavior via instructions/template/messages.
True weight fine-tuning (LoRA/SFT) is typically done outside Ollama, then imported.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import pandas as pd


SYSTEM_PROMPT = (
    "You are a manufacturing quality assistant. "
    "Given defect attributes, predict both targets as strict JSON with keys "
    "'severity' and 'repair_cost'. "
    "Allowed severity labels are Minor, Moderate, and Critical. "
    "repair_cost must be a number rounded to 2 decimals. "
    "Return only JSON and no extra text."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an Ollama llama2 fine-tune package for severity + repair cost."
    )
    parser.add_argument(
        "--data-path",
        default="defects_data.csv",
        help="Path to source CSV dataset (default: defects_data.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="ollama_finetune",
        help="Directory for generated artifacts (default: ollama_finetune)",
    )
    parser.add_argument(
        "--base-model",
        default="llama2",
        help="Base Ollama model to adapt (default: llama2)",
    )
    parser.add_argument(
        "--custom-model",
        default="defects-llama2",
        help="Name of generated Ollama model (default: defects-llama2)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Train split ratio between 0 and 1 (default: 0.9)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split reproducibility (default: 42)",
    )
    parser.add_argument(
        "--few-shot-count",
        type=int,
        default=30,
        help="How many train examples to embed in Modelfile as MESSAGE pairs (default: 30)",
    )
    parser.add_argument(
        "--create-model",
        action="store_true",
        help="Run `ollama create` after generating artifacts.",
    )
    return parser.parse_args()


def load_and_validate_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required = {"severity", "repair_cost"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    if "defect_date" in df.columns:
        df["defect_date"] = pd.to_datetime(df["defect_date"], errors="coerce")
        df["defect_year"] = df["defect_date"].dt.year
        df["defect_month"] = df["defect_date"].dt.month
        df["defect_dayofweek"] = df["defect_date"].dt.dayofweek

    df["repair_cost"] = pd.to_numeric(df["repair_cost"], errors="coerce")
    df["severity"] = df["severity"].astype(str)

    df = df.dropna(subset=["severity", "repair_cost"]).copy()
    df = df[df["severity"].str.lower().isin({"minor", "moderate", "critical"})].copy()

    # Remove high-cardinality ID columns from text prompt context.
    for col in ["defect_id"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    if df.empty:
        raise ValueError("No valid rows found after preprocessing.")

    return df


def row_to_user_prompt(row: pd.Series, feature_columns: List[str]) -> str:
    lines = ["Predict severity and repair_cost for this defect record:"]
    for col in feature_columns:
        value = row[col]
        if pd.isna(value):
            value = "unknown"
        lines.append(f"- {col}: {value}")
    return "\n".join(lines)


def row_to_assistant_json(row: pd.Series) -> str:
    payload = {
        "severity": str(row["severity"]).title(),
        "repair_cost": round(float(row["repair_cost"]), 2),
    }
    return json.dumps(payload, ensure_ascii=True)


def build_records(df: pd.DataFrame) -> List[Dict[str, object]]:
    target_cols = {"severity", "repair_cost"}
    feature_columns = [c for c in df.columns if c not in target_cols and c != "defect_date"]

    records: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        user_prompt = row_to_user_prompt(row, feature_columns)
        assistant_response = row_to_assistant_json(row)
        records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant_response},
                ]
            }
        )
    return records


def split_records(records: List[Dict[str, object]], train_ratio: float, seed: int):
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")

    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * train_ratio))
    split_idx = min(split_idx, len(shuffled) - 1)

    train_records = shuffled[:split_idx]
    valid_records = shuffled[split_idx:]
    return train_records, valid_records


def write_jsonl(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def create_modelfile(
    path: Path,
    base_model: str,
    train_records: List[Dict[str, object]],
    few_shot_count: int,
) -> None:
    few_shot_count = max(0, min(few_shot_count, len(train_records)))

    lines: List[str] = [
        f"FROM {base_model}",
        "",
        f'SYSTEM """{SYSTEM_PROMPT}"""',
        "PARAMETER temperature 0.1",
        "PARAMETER top_p 0.9",
        "PARAMETER num_ctx 4096",
        "",
    ]

    for record in train_records[:few_shot_count]:
        user = record["messages"][1]["content"]
        assistant = record["messages"][2]["content"]
        lines.append(f'MESSAGE user """{user}"""')
        lines.append(f'MESSAGE assistant """{assistant}"""')
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(path: Path, custom_model: str, base_model: str) -> None:
    content = f"""# Ollama Llama2 Fine-Tune Package

This folder contains artifacts generated from defects data where targets are:
- severity
- repair_cost

## Files
- train.jsonl: chat-style SFT training data
- valid.jsonl: chat-style validation data
- Modelfile: Ollama model recipe based on `{base_model}`

## Build model in Ollama
```powershell
ollama create {custom_model} -f Modelfile
```

## Run model
```powershell
ollama run {custom_model}
```

## Prompt format expected by this model
Ask for prediction from defect attributes and expect strict JSON output:
```json
{{"severity":"Minor|Moderate|Critical","repair_cost":123.45}}
```
"""
    path.write_text(content, encoding="utf-8")


def maybe_create_ollama_model(output_dir: Path, custom_model: str) -> None:
    if shutil.which("ollama") is None:
        raise RuntimeError(
            "Ollama CLI not found in PATH. Install Ollama or run without --create-model."
        )

    cmd = ["ollama", "create", custom_model, "-f", "Modelfile"]
    subprocess.run(cmd, cwd=str(output_dir), check=True)


def main() -> int:
    args = parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate_data(data_path)
    records = build_records(df)
    train_records, valid_records = split_records(records, args.train_ratio, args.seed)

    write_jsonl(output_dir / "train.jsonl", train_records)
    write_jsonl(output_dir / "valid.jsonl", valid_records)
    create_modelfile(
        output_dir / "Modelfile",
        base_model=args.base_model,
        train_records=train_records,
        few_shot_count=args.few_shot_count,
    )
    write_readme(output_dir / "README.md", args.custom_model, args.base_model)

    print(f"Prepared {len(records)} samples from {data_path}")
    print(f"Train samples: {len(train_records)}")
    print(f"Valid samples: {len(valid_records)}")
    print(f"Artifacts written to: {output_dir.resolve()}")

    if args.create_model:
        maybe_create_ollama_model(output_dir, args.custom_model)
        print(f"Created Ollama model: {args.custom_model}")
    else:
        print("Skipped `ollama create` (use --create-model to run it).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

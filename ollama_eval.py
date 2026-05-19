from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib import error, request

from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, precision_score, recall_score


def _post_ollama_generate(
    *,
    ollama_host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: int,
) -> str:
    url = f"{ollama_host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": user_prompt,
        "system": system_prompt,
        "stream": False,
        "format": "json",
    }

    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            parsed = json.loads(body)
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP error {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Failed to connect to Ollama host: {ollama_host}") from exc

    text = parsed.get("response")
    if not isinstance(text, str):
        raise RuntimeError(f"Unexpected Ollama response payload: {parsed}")
    return text


def _extract_messages(record: Dict[str, Any]) -> Tuple[str, str, str]:
    messages = record.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError("Invalid record format: 'messages' must be a list")

    system_msg = ""
    user_msg = ""
    assistant_msg = ""

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if role == "system":
            system_msg = content
        elif role == "user":
            user_msg = content
        elif role == "assistant":
            assistant_msg = content

    if not user_msg or not assistant_msg:
        raise ValueError("Record must include user and assistant messages")

    return system_msg, user_msg, assistant_msg


def _parse_target_json(text: str) -> Tuple[str, float]:
    candidate = text.strip()

    # If model wraps output in markdown fences or extra text, extract the first JSON object.
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?", "", candidate, flags=re.IGNORECASE).strip()
        if candidate.endswith("```"):
            candidate = candidate[:-3].strip()

    if not (candidate.startswith("{") and candidate.endswith("}")):
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if match:
            candidate = match.group(0)

    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object response")

    severity_raw = obj.get("severity", "")
    repair_raw = obj.get("repair_cost")

    # Severity can be a direct class label or a class-to-score mapping.
    if isinstance(severity_raw, dict):
        items = []
        for key, val in severity_raw.items():
            label = str(key).strip().title()
            if label in {"Minor", "Moderate", "Critical"}:
                try:
                    score = float(val)
                except (TypeError, ValueError):
                    continue
                items.append((label, score))
        if not items:
            raise ValueError(f"Invalid severity mapping: {severity_raw}")
        sev = max(items, key=lambda x: x[1])[0]
    else:
        sev = str(severity_raw).strip().title()
        if sev not in {"Minor", "Moderate", "Critical"}:
            raise ValueError(f"Invalid severity value: {sev}")

    # Repair cost can be a direct number or a class-to-cost mapping.
    if isinstance(repair_raw, dict):
        if sev in repair_raw:
            cost = float(repair_raw[sev])
        else:
            numeric_vals: List[float] = []
            for val in repair_raw.values():
                try:
                    numeric_vals.append(float(val))
                except (TypeError, ValueError):
                    continue
            if not numeric_vals:
                raise ValueError(f"Invalid repair_cost mapping: {repair_raw}")
            cost = sum(numeric_vals) / len(numeric_vals)
    else:
        cost = float(repair_raw)

    return sev, cost


def evaluate_ollama_model(
    *,
    model_name: str,
    eval_jsonl_path: str,
    ollama_host: str,
    timeout: int = 120,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    y_true_sev: List[str] = []
    y_pred_sev: List[str] = []
    y_true_cost: List[float] = []
    y_pred_cost: List[float] = []

    total = 0
    parsed_ok = 0
    parse_failures = 0
    request_failures = 0
    error_examples: List[str] = []

    with open(eval_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if max_samples is not None and total >= max_samples:
                break

            line = line.strip()
            if not line:
                continue

            total += 1
            record = json.loads(line)

            try:
                system_msg, user_msg, assistant_msg = _extract_messages(record)
                true_sev, true_cost = _parse_target_json(assistant_msg)
            except Exception as exc:
                parse_failures += 1
                if len(error_examples) < 5:
                    error_examples.append(f"Target parse error on sample {total}: {exc}")
                continue

            try:
                pred_text = _post_ollama_generate(
                    ollama_host=ollama_host,
                    model=model_name,
                    system_prompt=system_msg,
                    user_prompt=user_msg,
                    timeout=timeout,
                )
                pred_sev, pred_cost = _parse_target_json(pred_text)
                parsed_ok += 1
            except Exception as exc:
                request_failures += 1
                if len(error_examples) < 5:
                    error_examples.append(f"Inference error on sample {total}: {exc}")
                continue

            y_true_sev.append(true_sev)
            y_pred_sev.append(pred_sev)
            y_true_cost.append(true_cost)
            y_pred_cost.append(pred_cost)

    if parsed_ok == 0:
        raise RuntimeError(
            "No successful predictions were parsed. "
            "Check model behavior, Ollama host, or eval dataset format."
        )

    rmse = math.sqrt(mean_squared_error(y_true_cost, y_pred_cost))
    mae = mean_absolute_error(y_true_cost, y_pred_cost)

    return {
        "model_name": model_name,
        "eval_jsonl_path": eval_jsonl_path,
        "ollama_host": ollama_host,
        "samples_total": total,
        "samples_scored": parsed_ok,
        "target_parse_failures": parse_failures,
        "inference_failures": request_failures,
        "coverage": parsed_ok / total if total else 0.0,
        "severity_f1_macro": f1_score(y_true_sev, y_pred_sev, average="macro"),
        "severity_precision_macro": precision_score(
            y_true_sev, y_pred_sev, average="macro", zero_division=0
        ),
        "severity_recall_macro": recall_score(
            y_true_sev, y_pred_sev, average="macro", zero_division=0
        ),
        "repair_cost_mae": mae,
        "repair_cost_rmse": rmse,
        "error_examples": error_examples,
    }

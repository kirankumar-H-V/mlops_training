from __future__ import annotations

import glob
import os
import pickle
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ollama_eval import evaluate_ollama_model

MODEL_SEARCH_DIR = os.getenv("MODEL_SEARCH_DIR", ".")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

REPAIR_FEATURES = [
    "product_id",
    "defect_type",
    "defect_location",
    "inspection_method",
    "severity",
    "defect_year",
    "defect_month",
    "defect_dayofweek",
]

SEVERITY_FEATURES = [
    "product_id",
    "defect_type",
    "defect_location",
    "inspection_method",
    "repair_cost",
    "defect_year",
    "defect_month",
    "defect_dayofweek",
]


class BatchPredictionRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(..., min_length=1)


class OllamaEvaluationRequest(BaseModel):
    model_name: str = Field(..., min_length=1)
    eval_jsonl_path: str = "ollama_finetune/valid.jsonl"
    ollama_host: str = OLLAMA_HOST
    timeout: int = Field(default=120, ge=1, le=600)
    max_samples: int | None = Field(default=None, ge=1)


app = FastAPI(title="Defects ML API", version="1.0.0")


def _find_model(pattern: str) -> str:
    search_dirs = [MODEL_SEARCH_DIR, "web"]
    for model_dir in search_dirs:
        files = sorted(glob.glob(os.path.join(model_dir, pattern)))
        if files:
            return files[0]
    raise FileNotFoundError(f"No model found for pattern: {pattern}")


def _load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def _get_expected_columns(model) -> List[str]:
    try:
        preprocess = model.named_steps.get("preprocess")
        if preprocess is not None and hasattr(preprocess, "feature_names_in_"):
            return list(preprocess.feature_names_in_)
        if preprocess is not None and hasattr(preprocess, "transformers"):
            cols: List[str] = []
            for _, _, transformer_cols in preprocess.transformers:
                if isinstance(transformer_cols, list):
                    cols.extend(transformer_cols)
            # Preserve order and remove duplicates.
            if cols:
                return list(dict.fromkeys(cols))
    except Exception:
        pass
    return []


def _get_numeric_columns(model) -> List[str]:
    try:
        preprocess = model.named_steps.get("preprocess")
        if preprocess is not None and hasattr(preprocess, "transformers"):
            for transformer_name, _, transformer_cols in preprocess.transformers:
                if transformer_name == "num" and isinstance(transformer_cols, list):
                    return transformer_cols
    except Exception:
        pass
    return []


def _prepare_input(
    rows: List[Dict[str, Any]],
    model,
    fallback_cols: List[str],
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    expected_cols = _get_expected_columns(model)
    if not expected_cols:
        expected_cols = fallback_cols

    if df.empty:
        raise ValueError("No input rows provided.")

    if expected_cols:
        for col in expected_cols:
            if col not in df.columns:
                df[col] = None
        df = df[expected_cols]

    numeric_cols = _get_numeric_columns(model)
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if df.shape[1] == 0:
        raise ValueError("No usable input features were provided.")

    return df


@app.on_event("startup")
def startup_load_models() -> None:
    try:
        repair_path = _find_model("repair_cost_*.pkl")
        severity_path = _find_model("severity_*.pkl")

        app.state.repair_model = _load_pickle(repair_path)
        app.state.severity_model = _load_pickle(severity_path)
        app.state.repair_model_file = os.path.basename(repair_path)
        app.state.severity_model_file = os.path.basename(severity_path)
    except FileNotFoundError as e:
        raise RuntimeError(str(e)) from e


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "repair_model": getattr(app.state, "repair_model_file", None),
        "severity_model": getattr(app.state, "severity_model_file", None),
    }


@app.get("/")
def ui() -> FileResponse:
    return FileResponse("web/index.html")


@app.post("/predict/repair-cost")
def predict_repair_cost(request: BatchPredictionRequest) -> Dict[str, Any]:
    try:
        X = _prepare_input(request.rows, app.state.repair_model, REPAIR_FEATURES)
        preds = app.state.repair_model.predict(X)
        return {
            "model": app.state.repair_model_file,
            "predictions": [float(x) for x in preds],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")


@app.post("/predict/severity")
def predict_severity(request: BatchPredictionRequest) -> Dict[str, Any]:
    try:
        X = _prepare_input(request.rows, app.state.severity_model, SEVERITY_FEATURES)
        preds = app.state.severity_model.predict(X)
        return {
            "model": app.state.severity_model_file,
            "predictions": [str(x) for x in preds],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")


@app.post("/evaluate/ollama")
def evaluate_ollama(request: OllamaEvaluationRequest) -> Dict[str, Any]:
    try:
        if not os.path.exists(request.eval_jsonl_path):
            raise HTTPException(
                status_code=404,
                detail=f"Evaluation dataset not found: {request.eval_jsonl_path}",
            )

        result = evaluate_ollama_model(
            model_name=request.model_name,
            eval_jsonl_path=request.eval_jsonl_path,
            ollama_host=request.ollama_host,
            timeout=request.timeout,
            max_samples=request.max_samples,
        )
        return {"status": "ok", "metrics": result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Evaluation failed: {e}")

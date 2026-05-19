# Ollama Llama2 Fine-Tune Package

This folder contains artifacts generated from defects data where targets are:
- severity
- repair_cost

## Files
- train.jsonl: chat-style SFT training data
- valid.jsonl: chat-style validation data
- Modelfile: Ollama model recipe based on `llama2`

## Build model in Ollama
```powershell
ollama create defects-llama2 -f Modelfile
```

## Run model
```powershell
ollama run defects-llama2
```

## Prompt format expected by this model
Ask for prediction from defect attributes and expect strict JSON output:
```json
{"severity":"Minor|Moderate|Critical","repair_cost":123.45}
```

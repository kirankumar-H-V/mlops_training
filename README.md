# MLOps Training: Defect Prediction API with DVC

This project trains and serves two ML models for manufacturing defect data:

- Repair cost regression model
- Severity classification model

It uses:

- FastAPI for serving predictions
- scikit-learn for training
- MLflow for experiment tracking
- DVC for data/model version control
- Git for code version control

## Project Structure

- `api.py`: FastAPI app with health check and prediction endpoints
- `retrain_models.py`: trains models and saves `.pkl` files in project root
- `defects_data.csv`: source dataset (tracked by DVC)
- `repair_cost_*.pkl`, `severity_*.pkl`: trained model files (tracked by DVC)
- `web/index.html`: basic web UI served from `/`
- `requirements-api.txt`: API dependencies

## Environment Setup (conda: mlops-eda)

Create and use your conda environment (if not already created):

```powershell
conda create -n mlops-eda python=3.13 -y
conda activate mlops-eda
```

Install dependencies:

```powershell
python -m pip install -r requirements-api.txt
python -m pip install dvc
```

If DVC errors with `_cffi_backend` missing on Windows, run:

```powershell
conda install -n mlops-eda cffi -y
```

## DVC Setup in This Repo

DVC has been initialized and tracking is configured for:

- `defects_data.csv` via `defects_data.csv.dvc`
- root-level model files via individual `.dvc` files

Useful DVC commands:

```powershell
dvc status
dvc add defects_data.csv
dvc add repair_cost_LinearRegression.pkl
dvc add severity_LogisticRegression.pkl
dvc repro   # if/when you add dvc.yaml pipelines
```

## Git + DVC Commit Workflow

After data or artifact changes:

```powershell
git add .dvc .dvcignore .gitignore defects_data.csv.dvc repair_cost_LinearRegression.pkl.dvc severity_LogisticRegression.pkl.dvc
git commit -m "Track updated data/artifacts with DVC"
```

Notes:

- Do not commit large data/model binaries directly to Git.
- Commit DVC pointer files (`*.dvc`) and DVC metadata instead.

## Train / Retrain Models

Run:

```powershell
python retrain_models.py
```

This creates/updates model `.pkl` files in the project root.
Each training candidate is also logged to MLflow in the `defect_prediction` experiment.

## MLflow Experiment Tracking

Run training to log experiments:

```powershell
python retrain_models.py
```

Start MLflow UI:

```powershell
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open:

- MLflow UI: `http://127.0.0.1:5000`

Logged items per run:

- Parameters: task, model_name, test_size
- Metrics: `rmse` (regression) or `f1_macro` (classification)
- Artifacts: serialized sklearn pipeline via MLflow model logging

After retraining, update DVC metadata:

```powershell
dvc add repair_cost_LinearRegression.pkl
dvc add severity_LogisticRegression.pkl
git add *.dvc .gitignore
git commit -m "Update model artifacts"
```

## Run API

Start FastAPI server:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- App UI: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Swagger docs: `http://127.0.0.1:8000/docs`

## Docker Deployment

Build image:

```powershell
docker build -t defects-api:latest .
```

Run container:

```powershell
docker run --rm -p 8000:8000 defects-api:latest
```

Open:

- App UI: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Swagger docs: `http://127.0.0.1:8000/docs`

Optional model path override:

```powershell
docker run --rm -p 8000:8000 -e MODEL_SEARCH_DIR=. defects-api:latest
```

Docker Compose (easy management):

```powershell
docker compose up --build -d
docker compose logs -f
docker compose down
```

## Prediction Endpoints

### POST `/predict/repair-cost`

Request body:

```json
{
  "rows": [
    {
      "product_id": "P123",
      "defect_type": "scratch",
      "defect_location": "panel",
      "inspection_method": "visual",
      "severity": "medium",
      "defect_year": 2026,
      "defect_month": 5,
      "defect_dayofweek": 1
    }
  ]
}
```

### POST `/predict/severity`

Request body:

```json
{
  "rows": [
    {
      "product_id": "P123",
      "defect_type": "scratch",
      "defect_location": "panel",
      "inspection_method": "visual",
      "repair_cost": 120.5,
      "defect_year": 2026,
      "defect_month": 5,
      "defect_dayofweek": 1
    }
  ]
}
```

## Optional: Add a DVC Remote

To share data/artifacts across machines, configure a remote storage:

```powershell
dvc remote add -d storage <remote-url>
dvc push
dvc pull
```

Examples of `<remote-url>`:

- local path: `D:/dvc-storage/mlops_training`
- S3 bucket URL
- Azure Blob URL
- GCS URL

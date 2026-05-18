import pickle

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import f1_score, mean_squared_error, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "defects_data.csv"
EXPERIMENT_NAME = "defect_prediction"

mlflow.set_experiment(EXPERIMENT_NAME)

df = pd.read_csv(DATA_PATH)
if "defect_date" in df.columns:
    df["defect_date"] = pd.to_datetime(df["defect_date"], errors="coerce")


# -------- Repair cost regressor --------
reg_df = df.copy()
reg_df["repair_cost"] = pd.to_numeric(reg_df["repair_cost"], errors="coerce")
reg_df = reg_df.dropna(subset=["repair_cost"])

if "defect_date" in reg_df.columns:
    reg_df["defect_year"] = reg_df["defect_date"].dt.year
    reg_df["defect_month"] = reg_df["defect_date"].dt.month
    reg_df["defect_dayofweek"] = reg_df["defect_date"].dt.dayofweek
    reg_df = reg_df.drop(columns=["defect_date"])

for col in ["defect_id"]:
    if col in reg_df.columns:
        reg_df = reg_df.drop(columns=[col])

X_reg = reg_df.drop(columns=["repair_cost"])
y_reg = reg_df["repair_cost"]

cat_reg = X_reg.select_dtypes(include=["object", "category"]).columns.tolist()
num_reg = X_reg.select_dtypes(include=[np.number]).columns.tolist()

pre_reg = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), num_reg),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_reg,
        ),
    ]
)

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    ),
}

best_reg_name = None
best_reg_pipe = None
best_rmse = float("inf")

for name, mdl in reg_models.items():
    with mlflow.start_run(run_name=f"repair_cost_{name}"):
        pipe = Pipeline(steps=[("preprocess", pre_reg), ("model", mdl)])
        pipe.fit(Xr_train, yr_train)
        pred = pipe.predict(Xr_test)
        rmse = float(np.sqrt(mean_squared_error(yr_test, pred)))

        mlflow.log_param("task", "repair_cost_regression")
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(pipe, name="model")

    if rmse < best_rmse:
        best_rmse = rmse
        best_reg_name = name
        best_reg_pipe = pipe

reg_path = f"repair_cost_{best_reg_name}.pkl"
with open(reg_path, "wb") as f:
    pickle.dump(best_reg_pipe, f)


# -------- Severity classifier --------
clf_df = df.copy().dropna(subset=["severity"])
clf_df["severity"] = clf_df["severity"].astype(str)

if "defect_date" in clf_df.columns:
    clf_df["defect_year"] = clf_df["defect_date"].dt.year
    clf_df["defect_month"] = clf_df["defect_date"].dt.month
    clf_df["defect_dayofweek"] = clf_df["defect_date"].dt.dayofweek
    clf_df = clf_df.drop(columns=["defect_date"])

for col in ["defect_id"]:
    if col in clf_df.columns:
        clf_df = clf_df.drop(columns=[col])

X_clf = clf_df.drop(columns=["severity"])
y_clf = clf_df["severity"]

cat_clf = X_clf.select_dtypes(include=["object", "category"]).columns.tolist()
num_clf = X_clf.select_dtypes(include=[np.number]).columns.tolist()

pre_clf = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), num_clf),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            cat_clf,
        ),
    ]
)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

clf_models = {
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    ),
}

best_clf_name = None
best_clf_pipe = None
best_f1 = -1.0

for name, mdl in clf_models.items():
    with mlflow.start_run(run_name=f"severity_{name}"):
        pipe = Pipeline(steps=[("preprocess", pre_clf), ("model", mdl)])
        pipe.fit(Xc_train, yc_train)
        pred = pipe.predict(Xc_test)
        f1 = float(f1_score(yc_test, pred, average="macro"))
        precision = float(precision_score(yc_test, pred, average="macro", zero_division=0))
        recall = float(recall_score(yc_test, pred, average="macro", zero_division=0))

        mlflow.log_param("task", "severity_classification")
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_metric("f1_macro", f1)
        mlflow.log_metric("precision_macro", precision)
        mlflow.log_metric("recall_macro", recall)
        mlflow.sklearn.log_model(pipe, name="model")

    if f1 > best_f1:
        best_f1 = f1
        best_clf_name = name
        best_clf_pipe = pipe

clf_path = f"severity_{best_clf_name}.pkl"
with open(clf_path, "wb") as f:
    pickle.dump(best_clf_pipe, f)

print("Saved:")
print("-", reg_path)
print("-", clf_path)

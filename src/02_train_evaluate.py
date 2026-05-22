from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, dict]:
    data_path = OUTPUT_DIR / "census_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError("Run src/01_preprocess.py before training.")
    df = pd.read_csv(data_path)
    metadata = json.loads((OUTPUT_DIR / "feature_metadata.json").read_text())
    return df, metadata


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25, sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_features),
            ("cat", categorical, categorical_features),
        ]
    )


def top_k_table(y_true: np.ndarray, score: np.ndarray, weight: np.ndarray) -> list[dict]:
    base_rate = np.average(y_true, weights=weight)
    rows = []
    order = np.argsort(-score)
    for frac in [0.01, 0.05, 0.10, 0.20]:
        n = max(1, int(len(y_true) * frac))
        idx = order[:n]
        precision = np.average(y_true[idx], weights=weight[idx])
        rows.append(
            {
                "top_fraction": frac,
                "rows_targeted": int(n),
                "weighted_precision": float(precision),
                "lift_vs_base": float(precision / base_rate),
            }
        )
    return rows


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_idx]), float(f1[best_idx])


def evaluate_model(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: np.ndarray, w_test: np.ndarray) -> dict:
    score = model.predict_proba(x_test)[:, 1]
    threshold, best_f1 = best_f1_threshold(y_test, score)
    pred = (score >= threshold).astype(int)
    return {
        "model": name,
        "roc_auc_weighted": float(roc_auc_score(y_test, score, sample_weight=w_test)),
        "pr_auc_weighted": float(average_precision_score(y_test, score, sample_weight=w_test)),
        "threshold_max_f1_unweighted": threshold,
        "max_f1_unweighted": best_f1,
        "confusion_matrix_weighted": confusion_matrix(y_test, pred, sample_weight=w_test).round(2).tolist(),
        "classification_report_weighted": classification_report(
            y_test,
            pred,
            sample_weight=w_test,
            target_names=["<=50K", ">50K"],
            output_dict=True,
            zero_division=0,
        ),
        "top_k": top_k_table(y_test, score, w_test),
    }


def train() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df, metadata = load_data()

    numeric_features = metadata["numeric_features"]
    categorical_features = metadata["categorical_features"]
    feature_cols = numeric_features + categorical_features

    x = df[feature_cols]
    y = df["target"].to_numpy()
    weight = df["weight"].to_numpy()
    x_train, x_test, y_train, y_test, w_train, w_test = train_test_split(
        x,
        y,
        weight,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    preprocessor = make_preprocessor(numeric_features, categorical_features)
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=220,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            early_stopping=True,
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []
    fitted = {}
    for name, estimator in models.items():
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        model.fit(x_train, y_train, model__sample_weight=w_train)
        fitted[name] = model
        result = evaluate_model(name, model, x_test, y_test, w_test)
        results.append(result)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        logger.info(
            "Finished %s: weighted_roc_auc=%.4f weighted_pr_auc=%.4f max_f1=%.4f",
            name,
            result["roc_auc_weighted"],
            result["pr_auc_weighted"],
            result["max_f1_unweighted"],
        )

    best = max(results, key=lambda row: row["pr_auc_weighted"])
    (OUTPUT_DIR / "classification_metrics.json").write_text(
        json.dumps(
            {
                "split": {
                    "test_size": 0.2,
                    "random_state": 42,
                    "stratified_by": "target",
                },
                "best_model_by_pr_auc": best["model"],
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote %s", OUTPUT_DIR / "classification_metrics.json")
    logger.info(
        "Best model by weighted PR-AUC: %s (ROC-AUC=%.4f, PR-AUC=%.4f)",
        best["model"],
        best["roc_auc_weighted"],
        best["pr_auc_weighted"],
    )
    for row in best["top_k"]:
        logger.info(
            "Best model Top %.0f%%: rows=%s weighted_precision=%.4f lift=%.2fx",
            row["top_fraction"] * 100,
            row["rows_targeted"],
            row["weighted_precision"],
            row["lift_vs_base"],
        )


if __name__ == "__main__":
    train()

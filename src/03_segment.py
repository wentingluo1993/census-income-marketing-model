from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SEGMENT_NUMERIC = [
    "age",
    "wage per hour",
    "capital gains",
    "capital losses",
    "dividends from stocks",
    "num persons worked for employer",
    "weeks worked in year",
]
SEGMENT_CATEGORICAL = [
    "class of worker",
    "education",
    "marital stat",
    "major industry code",
    "major occupation code",
    "race",
    "sex",
    "full or part time employment stat",
    "tax filer stat",
    "detailed household summary in household",
    "citizenship",
    "own business or self employed",
    "veterans benefits",
    "year",
]


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, SEGMENT_NUMERIC),
            ("cat", categorical, SEGMENT_CATEGORICAL),
        ]
    )


def top_modes(frame: pd.DataFrame, columns: list[str], n: int = 3) -> dict[str, str]:
    result = {}
    for col in columns:
        values = frame[col].value_counts(normalize=True).head(n)
        result[col] = "; ".join(f"{idx} ({val:.1%})" for idx, val in values.items())
    return result


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(OUTPUT_DIR / "census_clean.csv")
    features = SEGMENT_NUMERIC + SEGMENT_CATEGORICAL

    sample = df.sample(n=min(60000, len(df)), random_state=42)
    preprocessor = make_preprocessor()
    x_sample = preprocessor.fit_transform(sample[features])

    candidates = []
    fitted = {}
    for k in range(4, 9):
        model = MiniBatchKMeans(
            n_clusters=k,
            random_state=42,
            batch_size=4096,
            n_init=10,
            max_iter=200,
        )
        labels = model.fit_predict(x_sample)
        eval_idx = np.random.default_rng(42).choice(
            x_sample.shape[0],
            size=min(8000, x_sample.shape[0]),
            replace=False,
        )
        sil = silhouette_score(x_sample[eval_idx], labels[eval_idx])
        candidates.append({"k": k, "inertia": float(model.inertia_), "sampled_silhouette": float(sil)})
        fitted[k] = model

    best_k = max(candidates, key=lambda row: row["sampled_silhouette"])["k"]
    best_model = fitted[best_k]
    full_matrix = preprocessor.transform(df[features])
    df["segment"] = best_model.predict(full_matrix)

    profiles = []
    categorical_profile_cols = [
        "education",
        "marital stat",
        "class of worker",
        "major occupation code",
        "full or part time employment stat",
        "sex",
    ]
    for segment, group in df.groupby("segment"):
        weight_sum = group["weight"].sum()
        profile = {
            "segment": int(segment),
            "rows": int(len(group)),
            "row_share": float(len(group) / len(df)),
            "weighted_population": float(weight_sum),
            "weighted_population_share": float(weight_sum / df["weight"].sum()),
            "positive_rate": float(group["target"].mean()),
            "weighted_positive_rate": float(group.loc[group["target"].eq(1), "weight"].sum() / weight_sum),
            "avg_age": float(np.average(group["age"], weights=group["weight"])),
            "avg_weeks_worked": float(np.average(group["weeks worked in year"], weights=group["weight"])),
            "avg_dividends": float(np.average(group["dividends from stocks"], weights=group["weight"])),
            "top_categories": top_modes(group, categorical_profile_cols),
        }
        profiles.append(profile)

    profiles = sorted(profiles, key=lambda row: row["weighted_positive_rate"], reverse=True)
    (OUTPUT_DIR / "segments.csv").write_text(
        df[["segment", "target", "weight"] + features].to_csv(index=False),
        encoding="utf-8",
    )
    (OUTPUT_DIR / "segmentation_metrics.json").write_text(
        json.dumps(
            {
                "feature_set": features,
                "candidate_k": candidates,
                "selected_k": best_k,
                "profiles": profiles,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    joblib.dump({"preprocessor": preprocessor, "model": best_model}, MODEL_DIR / "segmentation_kmeans.joblib")
    logger.info("Wrote %s", OUTPUT_DIR / "segments.csv")
    logger.info("Wrote %s", OUTPUT_DIR / "segmentation_metrics.json")
    logger.info("Wrote %s", MODEL_DIR / "segmentation_kmeans.joblib")
    logger.info("Selected k=%s", best_k)
    for row in profiles:
        logger.info(
            "Segment %s: rows=%s weighted_share=%.4f weighted_positive_rate=%.4f avg_age=%.1f avg_weeks=%.1f",
            row["segment"],
            row["rows"],
            row["weighted_population_share"],
            row["weighted_positive_rate"],
            row["avg_age"],
            row["avg_weeks_worked"],
        )


if __name__ == "__main__":
    main()

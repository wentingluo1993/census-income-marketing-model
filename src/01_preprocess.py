from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from pandas.api.types import is_string_dtype


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "census-bureau.data"
COLUMNS_PATH = BASE_DIR / "census-bureau.columns"
OUTPUT_DIR = BASE_DIR / "outputs"

NUMERIC_FEATURES = [
    "age",
    "wage per hour",
    "capital gains",
    "capital losses",
    "dividends from stocks",
    "num persons worked for employer",
    "weeks worked in year",
]

IGNORE_AS_FEATURES = ["weight", "label", "target"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_raw() -> pd.DataFrame:
    columns = [
        line.strip()
        for line in COLUMNS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    df = pd.read_csv(
        DATA_PATH,
        header=None,
        names=columns,
        na_values="?",
        keep_default_na=False,
        skipinitialspace=True,
    )
    for col in df.columns:
        if is_string_dtype(df[col]):
            df[col] = df[col].str.strip()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["target"] = (df["label"] == "50000+.").astype("int8")

    for col in NUMERIC_FEATURES + ["weight"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    categorical_features = [
        col
        for col in df.columns
        if col not in NUMERIC_FEATURES and col not in IGNORE_AS_FEATURES
    ]
    for col in categorical_features:
        df[col] = df[col].fillna("__MISSING__")

    return df


def build_profile(df: pd.DataFrame) -> dict:
    feature_cols = [
        col for col in df.columns if col not in IGNORE_AS_FEATURES
    ]
    categorical_features = [
        col for col in feature_cols if col not in NUMERIC_FEATURES
    ]
    missing = df.replace("__MISSING__", pd.NA).isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    label_counts = df["label"].value_counts().to_dict()
    weighted_label = df.groupby("label")["weight"].sum().to_dict()
    positive_rate = float(df["target"].mean())
    weighted_positive_rate = float(df.loc[df["target"].eq(1), "weight"].sum() / df["weight"].sum())

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "model_feature_columns": int(len(feature_cols)),
        "numeric_feature_count": int(len(NUMERIC_FEATURES)),
        "categorical_feature_count": int(len(categorical_features)),
        "positive_class_rate": positive_rate,
        "weighted_positive_class_rate": weighted_positive_rate,
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "weighted_label_population": {str(k): float(v) for k, v in weighted_label.items()},
        "missing_values": {str(k): int(v) for k, v in missing.items()},
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": categorical_features,
        "excluded_from_model_features": IGNORE_AS_FEATURES,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = clean(load_raw())

    feature_cols = [col for col in df.columns if col not in IGNORE_AS_FEATURES]
    categorical_features = [col for col in feature_cols if col not in NUMERIC_FEATURES]
    metadata = {
        "target": "target",
        "label_column": "label",
        "weight_column": "weight",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": categorical_features,
        "excluded_from_model_features": IGNORE_AS_FEATURES,
    }

    df.to_csv(OUTPUT_DIR / "census_clean.csv", index=False)
    (OUTPUT_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    profile = build_profile(df)
    (OUTPUT_DIR / "data_profile.json").write_text(
        json.dumps(profile, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote %s", OUTPUT_DIR / "census_clean.csv")
    logger.info("Wrote %s", OUTPUT_DIR / "feature_metadata.json")
    logger.info("Wrote %s", OUTPUT_DIR / "data_profile.json")
    logger.info(
        "Rows=%s, features=%s, positive_rate=%.4f, weighted_positive_rate=%.4f",
        f"{profile['rows']:,}",
        profile["model_feature_columns"],
        profile["positive_class_rate"],
        profile["weighted_positive_class_rate"],
    )


if __name__ == "__main__":
    main()

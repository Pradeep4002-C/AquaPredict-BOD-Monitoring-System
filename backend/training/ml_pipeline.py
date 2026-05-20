import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

TARGET_COLUMN = "BOD"
BASE_FEATURES = ["pH", "COD", "DO", "TSS", "Temperature", "Turbidity", "FlowRate", "NH3"]
HIGH_LOAD_THRESHOLD = 500.0

FIELD_RANGES: Dict[str, Tuple[float, float | None]] = {
    "pH": (0.0, 14.0),
    "COD": (0.0, 2000.0),
    "DO": (0.0, 20.0),
    "TSS": (0.0, 2000.0),
    "Temperature": (0.0, 60.0),
    "Turbidity": (0.0, 5000.0),
    "FlowRate": (0.0, 100000.0),
    "NH3": (0.0, 1000.0),
    TARGET_COLUMN: (0.0, None),
}

FEATURE_COLUMNS = [
    "pH",
    "COD",
    "DO",
    "TSS",
    "Temperature",
    "Turbidity",
    "FlowRate",
    "NH3",
    "COD_DO_ratio",
    "Organic_Load",
    "High_Load_Flag",
    "COD_TSS",
    "NH3_TSS",
    "COD_log1p",
    "TSS_log1p",
    "Turbidity_log1p",
]


def classify_bod(bod: float, thresholds: dict[str, float]) -> str:
    if bod < thresholds["safe_threshold"]:
        return "Safe"
    if bod < thresholds["moderate_threshold"]:
        return "Moderate"
    return "Polluted"


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _clip_ranges(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        lower, upper = FIELD_RANGES[column]
        if upper is None:
            df[column] = df[column].clip(lower=lower)
        else:
            df[column] = df[column].clip(lower=lower, upper=upper)
    return df


def clean_training_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    columns = BASE_FEATURES + [TARGET_COLUMN]
    df = raw_df[columns].copy()
    df = _coerce_numeric(df, columns)
    df = df.dropna().drop_duplicates()
    df = _clip_ranges(df, columns)
    df = df[df["FlowRate"] > 0]

    # Outlier removal using either z-score (>3) or IQR on input features.
    feature_df = df[BASE_FEATURES]
    std = feature_df.std(ddof=0).replace(0, np.nan)
    z_score = ((feature_df - feature_df.mean()) / std).abs().fillna(0.0)
    z_outlier = (z_score > 3.0).any(axis=1)

    q1 = feature_df.quantile(0.25)
    q3 = feature_df.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    iqr_outlier = ((feature_df < lower) | (feature_df > upper)).any(axis=1)

    return df[~(z_outlier | iqr_outlier)].reset_index(drop=True)


def clip_and_prepare_input(input_df: pd.DataFrame) -> pd.DataFrame:
    df = input_df[BASE_FEATURES].copy()
    df = _coerce_numeric(df, BASE_FEATURES)
    df = _clip_ranges(df, BASE_FEATURES)
    df["FlowRate"] = df["FlowRate"].clip(lower=1e-5)
    return df


def build_features(input_df: pd.DataFrame) -> pd.DataFrame:
    base_df = clip_and_prepare_input(input_df)
    feature_df = base_df.copy()
    feature_df["COD_DO_ratio"] = feature_df["COD"] / (feature_df["DO"] + 1e-5)
    feature_df["Organic_Load"] = feature_df["COD"] + feature_df["TSS"] + feature_df["NH3"]
    feature_df["High_Load_Flag"] = (feature_df["Organic_Load"] > HIGH_LOAD_THRESHOLD).astype(float)
    feature_df["COD_TSS"] = feature_df["COD"] * feature_df["TSS"]
    feature_df["NH3_TSS"] = feature_df["NH3"] * feature_df["TSS"]
    feature_df["COD_log1p"] = np.log1p(feature_df["COD"])
    feature_df["TSS_log1p"] = np.log1p(feature_df["TSS"])
    feature_df["Turbidity_log1p"] = np.log1p(feature_df["Turbidity"])
    return feature_df[FEATURE_COLUMNS]


def inverse_target(y_log: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.expm1(y_log))


def round_metrics(r2: float, mae: float, rmse: float) -> dict:
    return {
        "r2_score": round(float(r2), 4),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
    }


def root_mse(mse: float) -> float:
    return float(math.sqrt(mse))

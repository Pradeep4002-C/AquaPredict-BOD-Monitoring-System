import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR.parent / "model"
DATASET_PATH = SCRIPT_DIR / "wastewater_bod_10000_rows.csv"
MODEL_OUTPUT_PATH = MODEL_DIR / "model.pkl"
SCALER_OUTPUT_PATH = MODEL_DIR / "scaler.pkl"
THRESHOLDS_OUTPUT_PATH = MODEL_DIR / "bod_status_thresholds.json"
METRICS_OUTPUT_PATH = MODEL_DIR / "metrics.json"

TARGET_COLUMN = "BOD"
RANDOM_STATE = 42
SYNTHETIC_ROWS = 250
HIGH_LOAD_THRESHOLD = 500.0
SAFE_BOD_THRESHOLD = 100.0
MODERATE_BOD_THRESHOLD = 300.0

BASE_FEATURES = ["pH", "COD", "DO", "TSS", "Temperature", "Turbidity", "FlowRate", "NH3"]
FEATURE_COLUMNS = [
    "pH",
    "COD",
    "DO",
    "TSS",
    "Temperature",
    "Turbidity",
    "FlowRate",
    "NH3",
    "Organic_Load",
    "COD_DO_ratio",
    "Pollution_Index",
]
MONOTONIC_CONSTRAINTS = [
    0,   # pH
    1,   # COD
    -1,  # DO
    1,   # TSS
    0,   # Temperature
    0,   # Turbidity
    0,   # FlowRate
    1,   # NH3
    1,   # Organic_Load
    1,   # COD_DO_ratio
    1,   # Pollution_Index
]
FIELD_RANGES = {
    "pH": (0.0, 14.0),
    "COD": (0.0, 2000.0),
    "DO": (0.0, 20.0),
    "TSS": (0.0, 2000.0),
    "Temperature": (0.0, 60.0),
    "Turbidity": (0.0, 5000.0),
    "FlowRate": (1e-5, 100000.0),
    "NH3": (0.0, 1000.0),
    TARGET_COLUMN: (0.0, None),
}

CASE_DEFAULTS = {"pH": 7.0, "Temperature": 25.0, "Turbidity": 50.0, "FlowRate": 100.0}
FIXED_TEST_CASES = {
    "LOW": {"COD": 50.0, "DO": 8.0, "TSS": 20.0, "NH3": 1.0},
    "MEDIUM": {
        "pH": 7.2,
        "COD": 280.0,
        "DO": 3.0,
        "TSS": 150.0,
        "Temperature": 28.0,
        "Turbidity": 70.0,
        "FlowRate": 115.0,
        "NH3": 25.0,
    },
    "HIGH": {"COD": 2000.0, "DO": 1.0, "TSS": 2000.0, "NH3": 1000.0, "Turbidity": 5000.0},
}


def complete_case(case_values):
    full_case = dict(CASE_DEFAULTS)
    full_case.update(case_values)
    return {column: float(full_case[column]) for column in BASE_FEATURES}


def fixed_case_frame():
    return pd.DataFrame([complete_case(values) for values in FIXED_TEST_CASES.values()], index=FIXED_TEST_CASES)


def clean_training_data(raw_df):
    columns = BASE_FEATURES + [TARGET_COLUMN]
    df = raw_df[columns].copy()
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna().drop_duplicates()
    for column, (lower, upper) in FIELD_RANGES.items():
        if upper is None:
            df = df[df[column] >= lower]
        else:
            df[column] = df[column].clip(lower=lower, upper=upper)
    df = df[df["FlowRate"] > 0]
    return df.reset_index(drop=True)


def generate_high_pollution_samples(row_count=SYNTHETIC_ROWS, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    accepted_batches = []
    while sum(len(batch) for batch in accepted_batches) < row_count:
        batch_size = row_count * 8
        batch_df = pd.DataFrame(
            {
                "pH": rng.uniform(6.2, 8.5, batch_size),
                "COD": rng.uniform(1200, 2000, batch_size),
                "DO": rng.uniform(0, 3, batch_size),
                "TSS": rng.uniform(800, 2000, batch_size),
                "Temperature": rng.uniform(25, 50, batch_size),
                "Turbidity": rng.uniform(1000, 5000, batch_size),
                "FlowRate": rng.uniform(80, 180, batch_size),
                "NH3": rng.uniform(200, 1000, batch_size),
            }
        )
        noise = rng.normal(0, 35, batch_size)
        batch_df[TARGET_COLUMN] = (
            0.3 * batch_df["COD"]
            + 0.2 * batch_df["TSS"]
            + 0.4 * batch_df["NH3"]
            - 5 * batch_df["DO"]
            + noise
        )
        accepted_batches.append(batch_df[batch_df[TARGET_COLUMN].between(300, 800)])

    synthetic_df = pd.concat(accepted_batches, ignore_index=True).head(row_count)
    synthetic_df[TARGET_COLUMN] = synthetic_df[TARGET_COLUMN].clip(lower=0)
    return synthetic_df


def build_features(input_df, feature_columns=None):
    features = input_df[BASE_FEATURES].copy()
    for column in BASE_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        lower, upper = FIELD_RANGES[column]
        features[column] = features[column].clip(lower=lower, upper=upper)
    features["FlowRate"] = features["FlowRate"].clip(lower=1e-5)
    features["Organic_Load"] = features["COD"] + features["TSS"] + features["NH3"]
    features["COD_DO_ratio"] = features["COD"] / (features["DO"] + 1e-5)
    features["Pollution_Index"] = np.cbrt(
        np.maximum(features["COD"], 0.0)
        * np.maximum(features["TSS"], 0.0)
        * np.maximum(features["NH3"], 0.0)
    )
    return features[feature_columns or FEATURE_COLUMNS]


def predict_with_pipeline(model, scaler, sample_df):
    return model.predict(scaler.transform(build_features(sample_df, FEATURE_COLUMNS)))


def calculate_metrics(y_true, y_pred):
    return {
        "r2_score": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(math.sqrt(mean_squared_error(y_true, y_pred))), 4),
    }


def sanitize_json_value(value):
    if value is None:
        return "not_applicable"
    if isinstance(value, dict):
        return {key: sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(item) for item in value]
    return value


def compute_status_thresholds(y_train_original):
    return {
        "safe_threshold": SAFE_BOD_THRESHOLD,
        "moderate_threshold": MODERATE_BOD_THRESHOLD,
    }


def classify_bod(bod, thresholds):
    if bod < thresholds["safe_threshold"]:
        return "Safe"
    if bod < thresholds["moderate_threshold"]:
        return "Moderate"
    return "Polluted"


def train_model(model, x_train, y_train, x_eval, y_eval):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_eval_scaled = scaler.transform(x_eval)
    model.fit(x_train_scaled, y_train)
    predictions = model.predict(x_eval_scaled)
    return model, scaler, predictions, calculate_metrics(y_eval, predictions)


def validate_fixed_cases(model, scaler):
    cases_df = fixed_case_frame()
    predictions = predict_with_pipeline(model, scaler, cases_df)
    return {case_name: float(value) for case_name, value in zip(FIXED_TEST_CASES, predictions)}


def print_case_predictions(label, predictions):
    print(f"{label}:")
    for case_name in FIXED_TEST_CASES:
        print(f"{case_name} -> {predictions[case_name]:.2f}")


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATASET_PATH)
    clean_df = clean_training_data(raw_df)
    high_value_count = int((clean_df[TARGET_COLUMN] > 300).sum())

    real_train_val_df, real_test_df = train_test_split(
        clean_df,
        test_size=0.15,
        random_state=RANDOM_STATE,
    )
    real_train_df, real_val_df = train_test_split(
        real_train_val_df,
        test_size=(15 / 85),
        random_state=RANDOM_STATE,
    )
    status_thresholds = compute_status_thresholds(real_train_df[TARGET_COLUMN].astype(float))

    print("Data analysis:")
    print(f"BOD min -> {clean_df[TARGET_COLUMN].min():.2f}")
    print(f"BOD max -> {clean_df[TARGET_COLUMN].max():.2f}")
    print(f"Samples >300 -> {high_value_count}")
    print(f"Safe threshold -> {status_thresholds['safe_threshold']:.2f}")
    print(f"Moderate threshold -> {status_thresholds['moderate_threshold']:.2f}")

    synthetic_df = generate_high_pollution_samples()
    print("\nSynthetic sample preview:")
    print(synthetic_df.head().round(2).to_string(index=False))

    train_df = pd.concat([real_train_df, synthetic_df], ignore_index=True)
    train_df = train_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    x_train = build_features(train_df, FEATURE_COLUMNS)
    y_train = train_df[TARGET_COLUMN].astype(float)
    x_val = build_features(real_val_df, FEATURE_COLUMNS)
    y_val = real_val_df[TARGET_COLUMN].astype(float)
    x_test = build_features(real_test_df, FEATURE_COLUMNS)
    y_test = real_test_df[TARGET_COLUMN].astype(float)

    model_specs = [
        (
            "HistGradientBoostingRegressor",
            HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.04,
                max_leaf_nodes=31,
                l2_regularization=0.01,
                monotonic_cst=MONOTONIC_CONSTRAINTS,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    results = []
    for model_name, estimator in model_specs:
        model, scaler, val_predictions, val_metrics = train_model(estimator, x_train, y_train, x_val, y_val)
        test_predictions = model.predict(scaler.transform(x_test))
        test_metrics = calculate_metrics(y_test, test_predictions)
        fixed_predictions = validate_fixed_cases(model, scaler)
        results.append(
            {
                "name": model_name,
                "model": model,
                "scaler": scaler,
                "validation_metrics": val_metrics,
                "metrics": test_metrics,
                "fixed_predictions": fixed_predictions,
            }
        )

    for result in results:
        print(f"\n{result['name']} validation metrics -> {result['validation_metrics']}")
        print(f"{result['name']} real test metrics -> {result['metrics']}")
        print_case_predictions(result["name"], result["fixed_predictions"])

    selected = sorted(results, key=lambda result: (result["validation_metrics"]["rmse"], -result["validation_metrics"]["r2_score"]))[0]

    scaler_payload = {
        "scaler": selected["scaler"],
        "feature_columns": FEATURE_COLUMNS,
        "base_features": BASE_FEATURES,
        "field_ranges": FIELD_RANGES,
        "target_transform": "raw",
        "prediction_transform": "identity",
        "correction_factor": 1.0,
        "calibration_factor": 1.0,
        "status_thresholds": status_thresholds,
        "monotonic_constraints": MONOTONIC_CONSTRAINTS,
        "synthetic_rows": SYNTHETIC_ROWS,
        "case_defaults": CASE_DEFAULTS,
        "low_load_guard": {"enabled": False},
    }

    joblib.dump(selected["model"], MODEL_OUTPUT_PATH)
    joblib.dump(scaler_payload, SCALER_OUTPUT_PATH)
    with THRESHOLDS_OUTPUT_PATH.open("w", encoding="utf-8") as thresholds_file:
        json.dump(status_thresholds, thresholds_file, indent=2)

    metrics_payload = {
        "model_name": selected["name"],
        "selected_model": selected["name"],
        "dataset": DATASET_PATH.name,
        "real_rows": int(len(clean_df)),
        "real_train_rows": int(len(real_train_df)),
        "real_validation_rows": int(len(real_val_df)),
        "real_test_rows": int(len(real_test_df)),
        "synthetic_rows": int(len(synthetic_df)),
        "training_rows": int(len(train_df)),
        "real_data_share_in_training": round(float(len(real_train_df) / len(train_df)), 4),
        "bod_min": round(float(clean_df[TARGET_COLUMN].min()), 4),
        "bod_max": round(float(clean_df[TARGET_COLUMN].max()), 4),
        "real_samples_gt_300": high_value_count,
        "safe_threshold": round(status_thresholds["safe_threshold"], 6),
        "moderate_threshold": round(status_thresholds["moderate_threshold"], 6),
        "status_threshold_source": "configured operational BOD bands loaded from bod_status_thresholds.json",
        "target_transform": "raw",
        "prediction_transform": "identity",
        "feature_columns": FEATURE_COLUMNS,
        "monotonic_constraints": MONOTONIC_CONSTRAINTS,
        "model_params": sanitize_json_value(selected["model"].get_params()),
        "comparison_results": {
            result["name"]: {
                "validation_metrics": result["validation_metrics"],
                "real_test_metrics": result["metrics"],
                "fixed_test_outputs": {
                    case_name: round(value, 2) for case_name, value in result["fixed_predictions"].items()
                },
            }
            for result in results
        },
        "validation_cases": {
            case_name: {
                "predicted_bod": round(value, 2),
                "status": classify_bod(value, status_thresholds),
            }
            for case_name, value in selected["fixed_predictions"].items()
        },
        **selected["metrics"],
    }

    with METRICS_OUTPUT_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_payload, metrics_file, indent=2)

    print("\nSelected model:", selected["name"])
    print_case_predictions("Final validation", selected["fixed_predictions"])
    print(f"Saved {MODEL_OUTPUT_PATH}, {SCALER_OUTPUT_PATH}, {THRESHOLDS_OUTPUT_PATH}, {METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()

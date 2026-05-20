import json
import math
import os
import time
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# API Configuration
API_VERSION = "v1"
API_VERSION_PREFIX = f"/api/{API_VERSION}"
IS_DEV_MODE = (
    os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    or os.environ.get("FLASK_ENV", "").lower() == "development"
    or os.environ.get("API_KEY", "default-dev-key") == "default-dev-key"
)

# Create Flask application instance.
app = Flask(__name__)

# Configure CORS for local frontend development hosts.
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:4173",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:4173",
    "http://127.0.0.1:5173",
]

CORS(app, resources={r"/*": {"origins": ALLOWED_ORIGINS}})

# Configure rate limiting.
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=[] if IS_DEV_MODE else ["100 per hour"],
    storage_uri="memory://",
)

# Configuration from environment variables with absolute paths.
BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(BASE_DIR, os.environ.get("MODEL_FILE", os.path.join("model", "model.pkl")))
METRICS_PATH = os.path.join(BASE_DIR, os.environ.get("METRICS_FILE", os.path.join("model", "metrics.json")))
SCALER_PATH = os.path.join(BASE_DIR, os.environ.get("SCALER_FILE", os.path.join("model", "scaler.pkl")))
THRESHOLDS_PATH = os.path.join(
    BASE_DIR,
    os.environ.get("THRESHOLDS_FILE", os.path.join("model", "bod_status_thresholds.json")),
)
API_KEY = os.environ.get("API_KEY", "default-dev-key")

# Set maximum request size (16 MB).
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

# Same 8 input parameters used in the UI.
REQUIRED_FIELDS = [
    "pH",
    "COD",
    "DO",
    "TSS",
    "Temperature",
    "Turbidity",
    "FlowRate",
    "NH3",
]

# Realistic wastewater parameter ranges.
FIELD_RANGES = {
    "pH": (0.0, 14.0),
    "COD": (0.0, 2000.0),
    "DO": (0.0, 20.0),
    "TSS": (0.0, 2000.0),
    "Temperature": (0.0, 60.0),
    "Turbidity": (0.0, 5000.0),
    "FlowRate": (0.0, 100000.0),
    "NH3": (0.0, 1000.0),
}
STATUS_PRESENTATION = {
    "Safe": {
        "status_class": "result-safe",
        "status_label": "Safe",
        "active_segment": "safe",
        "color": "#16794f",
        "helper": "Water is in the lower BOD band configured by the backend model service.",
        "recommendation": "Continue routine monitoring and standard discharge checks.",
    },
    "Moderate": {
        "status_class": "result-moderate",
        "status_label": "Moderate",
        "active_segment": "moderate",
        "color": "#b96a10",
        "helper": "BOD is elevated and should be reviewed before discharge.",
        "recommendation": "Review aeration and filtration performance before discharge.",
    },
    "Polluted": {
        "status_class": "result-polluted",
        "status_label": "Polluted",
        "active_segment": "polluted",
        "color": "#b84040",
        "helper": "BOD exceeds the polluted threshold configured by the backend model service.",
        "recommendation": "Prioritize treatment action and hold discharge until quality improves.",
    },
}
DEFAULT_FEATURE_COLUMNS = [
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


def load_model():
    """
    Load the trained model from disk.
    Returns (model_object, error_message).
    """
    if not os.path.exists(MODEL_PATH):
        return None, f"Model file not found: {MODEL_PATH}"

    try:
        model_object = joblib.load(MODEL_PATH)
        return model_object, None
    except Exception as exc:
        return None, f"Failed to load model: {exc}"


def load_scaler_payload():
    """
    Load scaler and feature metadata from disk.
    Returns (payload_dict, error_message).
    """
    if not os.path.exists(SCALER_PATH):
        return None, f"Scaler file not found: {SCALER_PATH}"

    try:
        scaler_object = joblib.load(SCALER_PATH)
        if isinstance(scaler_object, dict):
            return scaler_object, None
        return {"scaler": scaler_object, "feature_columns": DEFAULT_FEATURE_COLUMNS}, None
    except Exception as exc:
        return None, f"Failed to load scaler: {exc}"


def load_status_thresholds():
    """
    Load BOD status thresholds from the backend threshold artifact.
    Returns (threshold_dict, error_message).
    """
    if not os.path.exists(THRESHOLDS_PATH):
        return None, f"Threshold file not found: {THRESHOLDS_PATH}"

    try:
        with open(THRESHOLDS_PATH, "r", encoding="utf-8") as thresholds_file:
            threshold_data = json.load(thresholds_file)

        safe_threshold = float(threshold_data["safe_threshold"])
        moderate_threshold = float(threshold_data["moderate_threshold"])
        if not safe_threshold < moderate_threshold:
            return None, "Invalid status thresholds: safe_threshold must be less than moderate_threshold"

        return {
            "safe_threshold": safe_threshold,
            "moderate_threshold": moderate_threshold,
        }, None
    except Exception as exc:
        return None, f"Failed to load thresholds: {exc}"


# Load model once when server starts.
model, model_load_error = load_model()
scaler_payload, scaler_load_error = load_scaler_payload()
status_thresholds, thresholds_load_error = load_status_thresholds()
scaler = scaler_payload.get("scaler") if scaler_payload else None
model_feature_columns = (
    scaler_payload.get("feature_columns", DEFAULT_FEATURE_COLUMNS) if scaler_payload else DEFAULT_FEATURE_COLUMNS
)
target_transform = scaler_payload.get("target_transform", "raw") if scaler_payload else "raw"
prediction_transform = scaler_payload.get("prediction_transform", "identity") if scaler_payload else "identity"


def get_payload_float(payload, key, default):
    if not payload:
        return default
    value = payload.get(key, default)
    if value is None:
        return default
    return float(value)


correction_factor = get_payload_float(scaler_payload, "correction_factor", 1.0)
calibration_factor = get_payload_float(scaler_payload, "calibration_factor", 1.0)


def build_model_features(input_data):
    """
    Apply the same feature engineering used by bod1.py.
    """
    sample_df = pd.DataFrame([input_data], columns=REQUIRED_FIELDS)
    feature_df = sample_df.copy()
    for field_name, (lower_limit, upper_limit) in FIELD_RANGES.items():
        if upper_limit is None:
            feature_df[field_name] = feature_df[field_name].clip(lower=lower_limit)
        else:
            feature_df[field_name] = feature_df[field_name].clip(lower=lower_limit, upper=upper_limit)
    feature_df["FlowRate"] = feature_df["FlowRate"].clip(lower=1e-5)

    feature_df["COD_DO_ratio"] = feature_df["COD"] / (feature_df["DO"] + 1e-5)
    feature_df["Organic_Load"] = feature_df["COD"] + feature_df["TSS"] + feature_df["NH3"]
    feature_df["Pollution_Index"] = np.cbrt(
        np.maximum(feature_df["COD"], 0.0)
        * np.maximum(feature_df["TSS"], 0.0)
        * np.maximum(feature_df["NH3"], 0.0)
    )

    return feature_df[model_feature_columns]


def inverse_target_transform(predicted_value):
    if target_transform == "raw" and prediction_transform == "identity":
        return float(predicted_value)
    if target_transform == "log1p" and prediction_transform == "expm1":
        return np.expm1(float(predicted_value))
    raise ValueError(
        f"Unsupported target transform configuration: target={target_transform}, prediction={prediction_transform}"
    )


def classify_bod(predicted_bod):
    if status_thresholds is None:
        raise ValueError("Status thresholds are unavailable")
    if predicted_bod < status_thresholds["safe_threshold"]:
        return "Safe"
    if predicted_bod < status_thresholds["moderate_threshold"]:
        return "Moderate"
    return "Polluted"


def sanitize_api_value(value):
    """Return JSON-safe API values with no NaN, infinity, or null values."""
    if value is None:
        return "not_applicable"
    if isinstance(value, dict):
        return {key: sanitize_api_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_api_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_api_value(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "not_applicable"
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        numeric_value = float(value)
        if math.isnan(numeric_value) or math.isinf(numeric_value):
            return "not_applicable"
        return numeric_value
    return value


def build_status_details(status):
    return dict(STATUS_PRESENTATION[status])


def build_range_guide():
    if status_thresholds is None:
        return []

    safe_threshold = status_thresholds["safe_threshold"]
    moderate_threshold = status_thresholds["moderate_threshold"]
    return [
        {
            "status": "Safe",
            "status_label": "Safe",
            "active_segment": "safe",
            "status_class": "result-safe",
            "color": STATUS_PRESENTATION["Safe"]["color"],
            "description": f"Below {safe_threshold:.2f} mg/L",
        },
        {
            "status": "Moderate",
            "status_label": "Moderate",
            "active_segment": "moderate",
            "status_class": "result-moderate",
            "color": STATUS_PRESENTATION["Moderate"]["color"],
            "description": f"{safe_threshold:.2f} to {moderate_threshold:.2f} mg/L",
        },
        {
            "status": "Polluted",
            "status_label": "Polluted",
            "active_segment": "polluted",
            "status_class": "result-polluted",
            "color": STATUS_PRESENTATION["Polluted"]["color"],
            "description": f"At or above {moderate_threshold:.2f} mg/L",
        },
    ]


def load_metrics_payload():
    if not os.path.exists(METRICS_PATH):
        return None, "Metrics file is not available"

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
            return json.load(metrics_file), None
    except json.JSONDecodeError:
        return None, "Metrics file is corrupted"
    except Exception as exc:
        return None, f"Failed to read metrics: {exc}"


def get_progress_percent(predicted_bod, status, metrics_data=None):
    bod = float(predicted_bod)
    if not math.isfinite(bod) or bod <= 0 or status_thresholds is None:
        return 0.0

    safe_threshold = status_thresholds["safe_threshold"]
    moderate_threshold = status_thresholds["moderate_threshold"]
    observed_max = None
    if metrics_data:
        try:
            observed_max = float(metrics_data.get("bod_max"))
        except (TypeError, ValueError):
            observed_max = None
    range_max = max(value for value in [observed_max, bod, moderate_threshold * 2] if value and value > 0)

    if status == "Safe" and safe_threshold > 0:
        return round(min(33.0, max(4.0, (bod / safe_threshold) * 33.0)), 2)

    if status == "Moderate" and moderate_threshold > safe_threshold:
        segment_progress = (bod - safe_threshold) / (moderate_threshold - safe_threshold)
        return round(min(66.0, max(34.0, 34.0 + segment_progress * 32.0)), 2)

    if status == "Polluted" and moderate_threshold > 0:
        polluted_range = max(range_max - moderate_threshold, 1.0)
        segment_progress = (bod - moderate_threshold) / polluted_range
        return round(min(100.0, max(67.0, 67.0 + segment_progress * 33.0)), 2)

    return round(min(100.0, max(0.0, (bod / range_max) * 100.0)), 2)


def validate_and_prepare_input(json_data):
    """
    Validate JSON payload and convert values to float.
    Returns (prepared_dict, error_message).
    """
    if json_data is None:
        return None, "Invalid JSON body. Send request with Content-Type: application/json."

    extra_fields = set(json_data.keys()) - set(REQUIRED_FIELDS)
    if extra_fields:
        required_str = ", ".join(REQUIRED_FIELDS)
        return None, f"Unexpected fields: {', '.join(extra_fields)}. Accepted fields: {required_str}."

    prepared_data = {}
    for field_name in REQUIRED_FIELDS:
        if field_name not in json_data:
            return None, f"Missing required field: '{field_name}'."

        try:
            field_value = float(json_data[field_name])
        except (TypeError, ValueError):
            return None, f"Invalid value for '{field_name}'. It must be numeric."

        if math.isnan(field_value) or math.isinf(field_value):
            return None, f"'{field_name}' cannot be NaN or infinity."

        lower_limit, upper_limit = FIELD_RANGES[field_name]
        if not (lower_limit <= field_value <= upper_limit):
            return None, f"'{field_name}' is out of allowed range ({lower_limit} to {upper_limit})."

        prepared_data[field_name] = field_value

    return prepared_data, None


def require_api_key(func):
    """
    Decorator to validate API key in Authorization header.
    """

    @wraps(func)
    def decorated_function(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")

        if not auth_header.startswith("Bearer "):
            app.logger.warning(
                "Request rejected: Missing or invalid Authorization header from %s",
                request.remote_addr,
            )
            return (
                jsonify(
                    {
                        "error": "Unauthorized",
                        "details": "Missing or invalid Authorization header",
                    }
                ),
                401,
            )

        provided_key = auth_header.split(" ", 1)[1]

        if provided_key != API_KEY:
            app.logger.warning("Request rejected: Invalid API key from %s", request.remote_addr)
            return jsonify({"error": "Unauthorized", "details": "Invalid API key"}), 401

        return func(*args, **kwargs)

    return decorated_function


@app.route("/", methods=["GET"])
def home():
    """Simple home route so browser users can verify server is running."""
    return jsonify(
        {
            "message": "BOD Prediction API is running.",
            "version": API_VERSION,
            "endpoints": {
                "predict": f"{API_VERSION_PREFIX}/predict (POST)",
                "health": f"{API_VERSION_PREFIX}/health (GET)",
                "metrics": f"{API_VERSION_PREFIX}/metrics (GET)",
            },
            "required_fields": REQUIRED_FIELDS,
            "authentication": "Required (Bearer token)",
        }
    )


@app.route("/health", methods=["GET"])
@app.route(f"{API_VERSION_PREFIX}/health", methods=["GET"])
@limiter.limit("1000 per hour", exempt_when=lambda: IS_DEV_MODE)
def health():
    """Health endpoint for uptime and availability checks."""
    if model is None or scaler is None or status_thresholds is None:
        return jsonify({"status": "error", "details": "Model failed to load"}), 500
    return jsonify(
        {
            "status": "healthy",
            "version": API_VERSION,
            "model_loaded": True,
            "scaler_loaded": True,
            "thresholds_loaded": True,
            "required_fields": REQUIRED_FIELDS,
        }
    ), 200


@app.route("/predict", methods=["POST"])
@app.route(f"{API_VERSION_PREFIX}/predict", methods=["POST"])
@limiter.limit("50 per hour", exempt_when=lambda: IS_DEV_MODE)
@require_api_key
def predict():
    """Predict BOD value from JSON input."""
    request_start = time.perf_counter()

    if model is None or scaler is None or status_thresholds is None:
        elapsed_ms = (time.perf_counter() - request_start) * 1000
        app.logger.error("POST /predict failed (model load). response_time_ms=%.2f", elapsed_ms)
        return (
            jsonify(
                {
                    "error": "Service unavailable",
                    "details": "Model service is not available",
                    "model_error": model_load_error,
                    "scaler_error": scaler_load_error,
                    "threshold_error": thresholds_load_error,
                }
            ),
            503,
        )

    payload = request.get_json(silent=True)

    input_data, input_error = validate_and_prepare_input(payload)
    if input_error:
        elapsed_ms = (time.perf_counter() - request_start) * 1000
        app.logger.warning("POST /predict rejected. response_time_ms=%.2f", elapsed_ms)
        return jsonify({"error": "Invalid input", "details": input_error}), 400

    try:
        feature_df = build_model_features(input_data)
        scaled_features = scaler.transform(feature_df)
        predicted_model_output = model.predict(scaled_features)[0]
        predicted_bod = inverse_target_transform(predicted_model_output)
        predicted_bod = max(0.0, predicted_bod * correction_factor * calibration_factor)
        predicted_bod = float(predicted_bod)
        if not math.isfinite(predicted_bod):
            raise ValueError("Model returned a non-finite prediction")

        status = classify_bod(predicted_bod)
        rounded_bod = round(predicted_bod, 2)
        metrics_data, _ = load_metrics_payload()
        status_details = build_status_details(status)

        elapsed_ms = (time.perf_counter() - request_start) * 1000
        app.logger.info(
            "POST /predict success. predicted_bod=%.2f status=%s response_time_ms=%.2f",
            rounded_bod,
            status,
            elapsed_ms,
        )

        return jsonify(
            {
                "predicted_bod": rounded_bod,
                "status": status,
                "safe_threshold": round(status_thresholds["safe_threshold"], 2),
                "moderate_threshold": round(status_thresholds["moderate_threshold"], 2),
                "status_details": status_details,
                "range_guide": build_range_guide(),
                "progress_percent": get_progress_percent(predicted_bod, status, metrics_data),
                "response_time_ms": round(elapsed_ms, 2),
            }
        )
    except Exception:
        elapsed_ms = (time.perf_counter() - request_start) * 1000
        app.logger.exception("POST /predict failed. response_time_ms=%.2f", elapsed_ms)
        return (
            jsonify(
                {
                    "error": "Prediction failed",
                    "details": "An unexpected error occurred during prediction",
                }
            ),
            500,
        )


@app.route("/metrics", methods=["GET"])
def metrics():
    """Return saved model metrics from model_metrics.json."""
    metrics_data, metrics_error = load_metrics_payload()
    if metrics_error == "Metrics file is not available":
        app.logger.warning("Metrics file not found at %s", METRICS_PATH)
        return jsonify({"error": "Metrics file not found"}), 404
    if metrics_error == "Metrics file is corrupted":
        app.logger.error("Invalid JSON in metrics file")
        return jsonify({"error": "Metrics file is corrupted"}), 500
    if metrics_error:
        app.logger.exception("Error reading metrics file: %s", metrics_error)
        return jsonify({"error": "Failed to read metrics"}), 500

    try:
        response = {
            "model_name": metrics_data.get("model_name", "BOD Prediction Model"),
            "r2_score": metrics_data.get("r2_score"),
            "mae": metrics_data.get("mae"),
            "rmse": metrics_data.get("rmse"),
            "safe_threshold": status_thresholds.get("safe_threshold") if status_thresholds else None,
            "moderate_threshold": status_thresholds.get("moderate_threshold") if status_thresholds else None,
            "range_guide": build_range_guide(),
        }

        for key, value in metrics_data.items():
            if key not in response:
                response[key] = value

        return jsonify(sanitize_api_value(response)), 200
    except Exception as exc:
        app.logger.exception("Error reading metrics file: %s", str(exc))
        return jsonify({"error": "Failed to read metrics"}), 500


@app.route(f"{API_VERSION_PREFIX}/metrics", methods=["GET"])
@require_api_key
def metrics_v1():
    """Return saved model metrics from model_metrics.json (API v1 - requires auth)."""
    metrics_data, metrics_error = load_metrics_payload()
    if metrics_error == "Metrics file is not available":
        app.logger.warning("Metrics file not found at %s", METRICS_PATH)
        return jsonify({"error": "Not found", "details": "Metrics file is not available"}), 404
    if metrics_error == "Metrics file is corrupted":
        app.logger.error("Invalid JSON in metrics file")
        return jsonify({"error": "Invalid data", "details": "Metrics file is corrupted"}), 500
    if metrics_error:
        app.logger.exception("Error reading metrics file: %s", metrics_error)
        return jsonify({"error": "Server error", "details": "Failed to read metrics"}), 500

    try:
        metrics_data["version"] = API_VERSION
        if status_thresholds:
            metrics_data["safe_threshold"] = status_thresholds["safe_threshold"]
            metrics_data["moderate_threshold"] = status_thresholds["moderate_threshold"]
        metrics_data["range_guide"] = build_range_guide()
        return jsonify(sanitize_api_value(metrics_data)), 200
    except Exception:
        app.logger.exception("Error reading metrics file")
        return jsonify({"error": "Server error", "details": "Failed to read metrics"}), 500


@app.errorhandler(429)
def rate_limit_exceeded(error):
    """Handle rate limit exceeded errors."""
    return jsonify({"error": "Rate limit exceeded", "details": "Too many requests"}), 429


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({"error": "Not found", "details": f"Endpoint {request.path} does not exist"}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    app.logger.exception("Internal server error")
    return jsonify({"error": "Internal server error", "details": "An unexpected error occurred"}), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() == "true"
    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5000"))

    if API_KEY == "default-dev-key" and not debug_mode:
        app.logger.warning("WARNING: Using default API key. Set API_KEY environment variable for production!")

    app.logger.info(f"Starting BOD Prediction API {API_VERSION} on {host}:{port}")
    app.run(host=host, port=port, debug=debug_mode)

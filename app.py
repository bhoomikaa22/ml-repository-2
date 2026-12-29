"""MineShield prediction API (college prototype).

The .pkl file is a complete pipeline (imputer -> scaler -> Random Forest),
so we pass it RAW values. The separate .joblib file is NOT used: it expects an
extra 'Unnamed: 0' column, and using it would scale the data twice.
"""
import math
import os
from datetime import datetime, timezone

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # reject huge requests

# Set ALLOWED_ORIGINS on Render to your dashboard URL(s), comma separated.
CORS(app, origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","))

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mineshield_rockfall_model.pkl")
model = joblib.load(MODEL_PATH)
FEATURES = list(model.feature_names_in_)        # exact names and order
CLASSES = [str(c) for c in model.classes_]      # High, Low, Medium

# (minimum, maximum); None = no limit. These are sanity limits inferred from
# the model's training statistics, not official definitions. Check them
# against your dataset's description.
LIMITS = {
    "slope_angle": (0, 90),
    "rock_strength": (0, None),
    "rainfall_mm": (0, None),
    "seismic_activity": (0, 1),
    "temperature_variation": (0, None),
    "soil_moisture": (0, 1),
    "vegetation_cover": (0, 100),
    "mining_depth": (0, None),
    "blasting_frequency": (0, None),
    "weathering_index": (0, 1),
    "human_activity_index": (0, 10),
    "rainfall_intensity": (0, None),
    "slope_stability_index": (None, None),
    "rockfall_density": (0, None),
    "rockfall_volume": (0, None),
}

latest = None  # last prediction; lost whenever the server restarts


def validate(data):
    """Return (clean_values, problems)."""
    values, missing, invalid = {}, [], {}
    for name in FEATURES:
        raw = data.get(name)
        if raw is None or raw == "":
            missing.append(name)
            continue
        try:
            if isinstance(raw, bool):
                raise ValueError
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            invalid[name] = "must be a finite number"
            continue
        low, high = LIMITS.get(name, (None, None))
        if (low is not None and number < low) or (high is not None and number > high):
            invalid[name] = f"must be between {low} and {high if high is not None else 'any'}"
            continue
        values[name] = number
    problems = {}
    if missing:
        problems["missing_fields"] = missing
    if invalid:
        problems["invalid_fields"] = invalid
    return values, problems


def error(message, status, **extra):
    return jsonify(success=False, error=message, **extra), status


@app.get("/")
def health():
    return jsonify(success=True, message="MineShield prediction API is running",
                   features=FEATURES, classes=CLASSES)


@app.post("/predict")
def predict():
    global latest
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Send a JSON object with Content-Type: application/json", 400)

    values, problems = validate(data)
    if problems:
        return error("Validation failed", 400, **problems)

    row = pd.DataFrame([values], columns=FEATURES)
    probabilities = model.predict_proba(row)[0]
    label = str(model.predict(row)[0])

    latest = {
        "success": True,
        "prediction": label,
        "confidence": round(float(max(probabilities)), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probabilities)},
        "alert": label == "High",
        "inputs_used": values,
        "ignored_fields": sorted(set(data) - set(FEATURES)),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "disclaimer": "Student prototype. Not validated for real mine safety.",
    }
    return jsonify(latest)


@app.get("/latest")
def get_latest():
    if latest is None:
        return error("No prediction yet", 404)
    return jsonify(latest)


@app.errorhandler(HTTPException)
def http_error(e):
    return error(e.description, e.code)


@app.errorhandler(Exception)
def server_error(e):
    app.logger.exception("Unexpected error")
    return error("Internal server error", 500)


if __name__ == "__main__":
    app.run(port=5000)

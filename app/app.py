import hashlib
import io
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

_F32_MAX = float(np.finfo(np.float32).max)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "trained" / "random_forest.pkl"

FEATURES = (
    {"name": "cement", "label": "Cement", "unit": "kg/m³"},
    {"name": "blast_furnace_slag", "label": "Blast furnace slag", "unit": "kg/m³"},
    {"name": "fly_ash", "label": "Fly ash", "unit": "kg/m³"},
    {"name": "water", "label": "Water", "unit": "kg/m³"},
    {"name": "superplasticizer", "label": "Superplasticizer", "unit": "kg/m³"},
    {"name": "coarse_aggregate", "label": "Coarse aggregate", "unit": "kg/m³"},
    {"name": "fine_aggregate", "label": "Fine aggregate", "unit": "kg/m³"},
    {"name": "age", "label": "Curing age", "unit": "days"},
)
FEATURE_COLUMNS = tuple(feature["name"] for feature in FEATURES)


MODEL_SHA256 = "4c43f9a21b14d35b8aeb31b50afab15658a5a425c2db00ca1b6a6d3f14ed7c59"


def _load_trained_model():
    data = MODEL_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Model file checksum mismatch")
    return joblib.load(io.BytesIO(data))


def create_app(model=None):
    app = Flask(__name__)
    app.config["MODEL"] = model

    @app.route("/", methods=["GET", "POST"])
    def index():
        values = {}
        errors = {}
        prediction = None

        if request.method == "POST":
            for feature in FEATURES:
                name = feature["name"]
                raw_value = request.form.get(name, "").strip()
                values[name] = raw_value

                try:
                    value = float(raw_value)
                except ValueError:
                    errors[name] = "Enter a valid number."
                    continue

                if not math.isfinite(value):
                    errors[name] = "Enter a finite number."
                elif value < 0:
                    errors[name] = "Value cannot be negative."
                elif name == "age" and value == 0:
                    errors[name] = "Curing age must be greater than zero."
                else:
                    values[name] = min(value, _F32_MAX)

            if not errors:
                model = app.config.get("MODEL")
                if model is None:
                    try:
                        model = _load_trained_model()
                        app.config["MODEL"] = model
                    except Exception:
                        app.logger.exception("Model loading failed")
                        for name in FEATURE_COLUMNS:
                            errors[name] = "The model is unavailable. Please try again later."

                if model is not None:
                    inputs = pd.DataFrame(
                        [[values[name] for name in FEATURE_COLUMNS]],
                        columns=FEATURE_COLUMNS,
                    )
                    try:
                        prediction = float(model.predict(inputs)[0])
                    except (ValueError, OverflowError):
                        app.logger.exception("Prediction failed")
                        for name in FEATURE_COLUMNS:
                            errors[name] = "Could not calculate a prediction for these values."
                        prediction = None

        model_type = "Random Forest Regressor"
        configured_model = app.config.get("MODEL")
        if configured_model is not None:
            cls_name = type(configured_model).__name__
            model_type = "Random Forest Regressor" if cls_name == "RandomForestRegressor" else cls_name

        return (
            render_template(
                "index.html",
                features=FEATURES,
                values=values,
                errors=errors,
                prediction=prediction,
                model_type=model_type,
            ),
            400 if errors else 200,
        )

    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.after_request
    def set_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
        )
        return response

    return app


app = create_app()


if __name__ == "__main__":
    # The built-in server is for local development only. Production uses Gunicorn.
    app.run(debug=False, host="127.0.0.1", port=int(os.getenv("PORT", "5000")))

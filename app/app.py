import math
import os
from pathlib import Path

import joblib
import pickle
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


def _load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)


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
                    except Exception as exc:
                        for name in FEATURE_COLUMNS:
                            errors[name] = f"Error loading model: {exc}"

                if model is not None:
                    inputs = pd.DataFrame(
                        [[values[name] for name in FEATURE_COLUMNS]],
                        columns=FEATURE_COLUMNS,
                    )
                    try:
                        prediction = float(model.predict(inputs)[0])
                    except (ValueError, OverflowError) as exc:
                        for name in FEATURE_COLUMNS:
                            errors[name] = str(exc)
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

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")

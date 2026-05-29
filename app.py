import pickle
import os
from pathlib import Path

import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "predictor_model.pkl"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "social-media-mental-health-demo-secret-key")


def load_model_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "predictor_model.pkl was not found. Run 'python train_model.py' before starting the Flask app."
        )

    with MODEL_PATH.open("rb") as model_file:
        artifact = pickle.load(model_file)

    required_keys = {"model", "features", "label_encoder"}
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        raise ValueError(f"Model file is missing required data: {', '.join(sorted(missing_keys))}")

    return artifact


artifact = load_model_artifact()
model = artifact["model"]
features = artifact["features"]
label_encoder = artifact["label_encoder"]

HOUR_INPUTS = {
    "daily_screen_time_hours": "daily_screen_time_min",
    "social_media_time_hours": "social_media_time_min",
    "physical_activity_hours": "physical_activity_min",
}


def build_model_input(form_data: dict) -> dict:
    input_values = {}

    for feature in features:
        if feature in HOUR_INPUTS.values():
            hour_field = next(
                field_name for field_name, minute_feature in HOUR_INPUTS.items() if minute_feature == feature
            )
            input_values[feature] = float(form_data[hour_field]) * 60
        else:
            input_values[feature] = float(form_data[feature])

    return input_values


@app.route("/")
def home():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    return render_template("index.html", prediction=None, form_data={})


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username and password:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("home"))

        error = "Enter any username and password to continue."

    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/predict", methods=["POST"])
def predict():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    form_data = request.form.to_dict()

    try:
        input_values = build_model_input(form_data)
        input_frame = pd.DataFrame([input_values], columns=features)

        encoded_prediction = model.predict(input_frame)
        raw_prediction = label_encoder.inverse_transform(encoded_prediction)[0]
        prediction = raw_prediction.replace("_", " ")
        prediction_confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_frame)[0]
            prediction_confidence = round(float(probabilities.max()) * 100, 1)

        return render_template(
            "index.html",
            prediction=prediction,
            prediction_confidence=prediction_confidence,
            form_data=form_data,
            error=None,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return render_template(
            "index.html",
            prediction=None,
            form_data=form_data,
            error=f"Please enter valid numeric values for every field. Details: {exc}",
        ), 400


if __name__ == "__main__":
    app.run(debug=True)

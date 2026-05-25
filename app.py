"""
Student Grade Prediction System - Flask Application

This file contains the backend logic for:
1) Loading the trained machine learning model and label encoders
2) Rendering the web interface
3) Validating and processing user input
4) Predicting and displaying student grades
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from flask import Flask, flash, render_template, request


# -----------------------------
# Flask App Configuration
# -----------------------------
app = Flask(__name__)
app.secret_key = "student-grade-prediction-secret-key"


# -----------------------------
# Project File Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "student_grade_model.pkl")
ENCODERS_PATH = os.path.join(BASE_DIR, "label_encoders.pkl")


# -----------------------------
# Model Feature Configuration
# -----------------------------
FEATURE_COLUMNS: List[str] = [
    "Student_Age",
    "Sex",
    "High_School_Type",
    "Scholarship",
    "Additional_Work",
    "Sports_activity",
    "Transportation",
    "Weekly_Study_Hours",
    "Attendance",
    "Reading",
    "Notes",
    "Listening_in_Class",
    "Project_work",
]

# Fields handled as numeric in the form
NUMERIC_FIELDS = {"Student_Age", "Weekly_Study_Hours"}

# Default dropdown options shown in frontend for encoded categorical fields
# (used only as fallback if encoder classes are unavailable).
DEFAULT_FIELD_OPTIONS: Dict[str, List[str]] = {
    "Sex": ["Male", "Female"],
    "High_School_Type": ["Private", "Public", "Other"],
    "Scholarship": ["None", "25%", "50%", "75%", "100%"],
    "Additional_Work": ["Yes", "No"],
    "Sports_activity": ["Yes", "No"],
    "Transportation": ["Bus", "Private", "Bicycle", "Walk", "Other"],
    "Attendance": ["Low", "Medium", "High"],
    "Reading": ["Never", "Sometimes", "Often"],
    "Notes": ["Never", "Sometimes", "Often"],
    "Listening_in_Class": ["Low", "Medium", "High"],
    "Project_work": ["No", "Yes"],
}


# -----------------------------
# Utility Mapping for Flexible Input
# -----------------------------
def normalize_categorical_value(field: str, raw_value: str) -> str:
    """
    Convert common form values to normalized labels expected by encoders.
    This keeps the app beginner-friendly and more tolerant to user input labels.
    """
    value = (raw_value or "").strip()
    lower = value.lower()

    mapping: Dict[str, Dict[str, str]] = {
        "Sex": {"male": "Male", "female": "Female"},
        "Additional_Work": {"yes": "Yes", "no": "No"},
        "Sports_activity": {"yes": "Yes", "no": "No"},
        "Project_work": {"yes": "Yes", "no": "No"},
        "Attendance": {"low": "Low", "medium": "Medium", "high": "High"},
        "Reading": {"never": "Never", "sometimes": "Sometimes", "often": "Often"},
        "Notes": {"never": "Never", "sometimes": "Sometimes", "often": "Often"},
        "Listening_in_Class": {"low": "Low", "medium": "Medium", "high": "High"},
        "High_School_Type": {
            "private": "Private",
            "public": "Public",
            "other": "Other",
        },
        "Transportation": {
            "bus": "Bus",
            "private": "Private",
            "bicycle": "Bicycle",
            "walk": "Walk",
            "other": "Other",
        },
        "Scholarship": {
            "none": "None",
            "0": "None",
            "25": "25%",
            "25%": "25%",
            "50": "50%",
            "50%": "50%",
            "75": "75%",
            "75%": "75%",
            "100": "100%",
            "100%": "100%",
        },
    }

    return mapping.get(field, {}).get(lower, value)


# -----------------------------
# Load ML Model and Encoders
# -----------------------------
model: Any = None
label_encoders: Dict[str, Any] = {}
model_load_error: str | None = None
FIELD_OPTIONS: Dict[str, List[str]] = {}

try:
    model = joblib.load(MODEL_PATH)
    label_encoders = joblib.load(ENCODERS_PATH)
except Exception as exc:  # pragma: no cover (runtime environment dependent)
    model_load_error = f"Could not load model files: {exc}"


def build_field_options() -> Dict[str, List[str]]:
    """
    Build dropdown options directly from encoder classes so frontend values
    always match the trained model's expected categories.
    """
    options: Dict[str, List[str]] = {}
    categorical_fields = [field for field in FEATURE_COLUMNS if field not in NUMERIC_FIELDS]

    for field in categorical_fields:
        encoder = label_encoders.get(field)
        if encoder is not None and hasattr(encoder, "classes_"):
            options[field] = [str(value) for value in encoder.classes_]
        else:
            options[field] = DEFAULT_FIELD_OPTIONS.get(field, [])

    return options


def resolve_value_from_encoder_classes(field: str, value: str) -> str:
    """
    Resolve a form value to the exact encoder class using case-insensitive
    matching. This prevents mismatches like 'medium' vs 'Medium'.
    """
    encoder = label_encoders.get(field)
    if encoder is None or not hasattr(encoder, "classes_"):
        return value

    for class_value in encoder.classes_:
        class_text = str(class_value)
        if class_text.lower() == value.lower():
            return class_text

    return value


# Initialize field options after loading encoders
FIELD_OPTIONS = build_field_options()


# -----------------------------
# Helper Functions
# -----------------------------
def validate_and_collect_form_data(form_data: Dict[str, str]) -> Dict[str, Any]:
    """
    Validate user input and return cleaned data.
    Raises ValueError with a readable message when validation fails.
    """
    cleaned: Dict[str, Any] = {}

    # Validate numeric fields
    try:
        student_age = int(str(form_data.get("Student_Age", "")).strip())
    except ValueError as exc:
        raise ValueError("Student age must be a valid integer.") from exc

    if student_age < 10 or student_age > 40:
        raise ValueError("Student age must be between 10 and 40.")
    cleaned["Student_Age"] = student_age

    try:
        weekly_hours = float(str(form_data.get("Weekly_Study_Hours", "")).strip())
    except ValueError as exc:
        raise ValueError("Weekly study hours must be a valid number.") from exc

    if weekly_hours < 0 or weekly_hours > 100:
        raise ValueError("Weekly study hours must be between 0 and 100.")
    cleaned["Weekly_Study_Hours"] = weekly_hours

    # Validate categorical fields
    categorical_fields = [field for field in FEATURE_COLUMNS if field not in NUMERIC_FIELDS]
    for field in categorical_fields:
        raw_value = str(form_data.get(field, "")).strip()
        if not raw_value:
            raise ValueError(f"{field.replace('_', ' ')} is required.")
        normalized_value = normalize_categorical_value(field, raw_value)
        cleaned[field] = resolve_value_from_encoder_classes(field, normalized_value)

    return cleaned


def encode_input_data(cleaned_data: Dict[str, Any]) -> pd.DataFrame:
    """
    Encode categorical values using loaded label encoders
    and return a DataFrame in the exact model feature order.
    """
    encoded_row: Dict[str, Any] = {}

    for column in FEATURE_COLUMNS:
        value = cleaned_data[column]

        # Numeric fields are passed directly
        if column in NUMERIC_FIELDS:
            encoded_row[column] = value
            continue

        # Encode categorical fields with saved encoders
        encoder = label_encoders.get(column)
        if encoder is None:
            raise ValueError(f"Encoder for '{column}' was not found.")

        try:
            encoded_value = encoder.transform([value])[0]
        except Exception as exc:
            known_classes = ", ".join(map(str, getattr(encoder, "classes_", [])))
            raise ValueError(
                f"Invalid value '{value}' for {column}. Supported values: {known_classes}"
            ) from exc

        encoded_row[column] = encoded_value

    return pd.DataFrame([encoded_row], columns=FEATURE_COLUMNS)


def decode_predicted_grade(prediction_value: Any) -> str:
    """
    Decode the model's numeric prediction back to grade label (e.g., AA)
    using Grade label encoder if available.
    """
    grade_encoder = label_encoders.get("Grade")
    if grade_encoder is not None:
        try:
            decoded = grade_encoder.inverse_transform(np.array([prediction_value]))[0]
            return str(decoded)
        except Exception:
            pass
    return str(prediction_value)


# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    """
    Render prediction page and process grade prediction requests.
    """
    predicted_grade = None

    if request.method == "POST":
        # If model failed to load, stop early with a clear message
        if model is None or model_load_error:
            flash("Model is not available. Please check .pkl files.", "danger")
            return render_template(
                "index.html",
                predicted_grade=predicted_grade,
                field_options=FIELD_OPTIONS,
                form_values=request.form,
            )

        try:
            # 1) Validate input values
            cleaned_data = validate_and_collect_form_data(request.form)

            # 2) Encode data and convert to DataFrame
            input_df = encode_input_data(cleaned_data)

            # 3) Predict grade using trained model
            prediction = model.predict(input_df)[0]

            # 4) Decode predicted label (e.g., AA)
            predicted_grade = decode_predicted_grade(prediction)
            flash("Prediction generated successfully.", "success")

        except ValueError as validation_error:
            flash(str(validation_error), "warning")
        except Exception as exc:
            flash(f"Unexpected error: {exc}", "danger")

    return render_template(
        "index.html",
        predicted_grade=predicted_grade,
        field_options=FIELD_OPTIONS,
        form_values=request.form if request.method == "POST" else {},
    )


# -----------------------------
# Application Entry Point
# -----------------------------
if __name__ == "__main__":
    # Run Flask app on localhost and port 5000
    app.run(host="127.0.0.1", port=5000, debug=True)

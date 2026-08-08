"""
predict.py
----------
Loads the trained model, scaler, and feature list to make final-grade
predictions for new students.

Can be used as a library (see `predict_student`) or run directly for a
quick demo prediction.
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

CATEGORICAL_COLS = ["parental_support", "internet_access", "study_group"]


def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
    return model, scaler, feature_columns


def predict_student(student: dict, model=None, scaler=None, feature_columns=None) -> float:
    """
    Predict the final grade for a single student.

    student: dict with keys matching the raw dataset columns, e.g.
        {
            "study_hours_per_week": 15,
            "attendance_percentage": 90,
            "previous_grade": 75,
            "assignments_completed": 85,
            "sleep_hours": 7,
            "extracurricular_hours": 3,
            "parental_support": "High",
            "internet_access": "Yes",
            "study_group": "Yes",
        }
    """
    if model is None or scaler is None or feature_columns is None:
        model, scaler, feature_columns = load_artifacts()

    df = pd.DataFrame([student])
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    # Ensure all expected columns are present (missing dummy columns = 0)
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[feature_columns]

    X_scaled = scaler.transform(df_encoded)
    prediction = model.predict(X_scaled)[0]
    return round(float(prediction), 2)


if __name__ == "__main__":
    example_student = {
        "study_hours_per_week": 18,
        "attendance_percentage": 92,
        "previous_grade": 78,
        "assignments_completed": 88,
        "sleep_hours": 7.5,
        "extracurricular_hours": 2,
        "parental_support": "High",
        "internet_access": "Yes",
        "study_group": "Yes",
    }

    predicted_grade = predict_student(example_student)
    print("Example student input:")
    for k, v in example_student.items():
        print(f"  {k}: {v}")
    print(f"\nPredicted final grade: {predicted_grade}")

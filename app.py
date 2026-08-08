"""
app.py
------
A small Flask API that exposes the trained student-performance model.

Run:
    python app.py

Then POST JSON to /predict, e.g.:

curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{
           "study_hours_per_week": 15,
           "attendance_percentage": 90,
           "previous_grade": 75,
           "assignments_completed": 85,
           "sleep_hours": 7,
           "extracurricular_hours": 3,
           "parental_support": "High",
           "internet_access": "Yes",
           "study_group": "Yes"
         }'
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from flask import Flask, request, jsonify
from predict import predict_student, load_artifacts

app = Flask(__name__)

# Load model artifacts once at startup
model, scaler, feature_columns = load_artifacts()

REQUIRED_FIELDS = [
    "study_hours_per_week",
    "attendance_percentage",
    "previous_grade",
    "assignments_completed",
    "sleep_hours",
    "extracurricular_hours",
    "parental_support",
    "internet_access",
    "study_group",
]


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Student Performance Prediction API",
        "endpoints": {"/predict": "POST student data to get a predicted final grade"},
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        prediction = predict_student(data, model, scaler, feature_columns)
        return jsonify({"predicted_final_grade": prediction})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

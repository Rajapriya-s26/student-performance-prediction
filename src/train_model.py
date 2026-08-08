"""
train_model.py
---------------
Trains multiple regression models to predict a student's final grade,
evaluates them, and saves the best-performing model + scaler + feature
list to the models/ directory using joblib.

Run:
    python src/train_model.py
"""

import os
import json
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_preprocessing import preprocess_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "student_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 3),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
        "R2": round(r2_score(y_true, y_pred), 4),
    }


def main():
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_columns = preprocess_pipeline(DATA_PATH)

    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42),
    }

    results = {}
    trained_models = {}

    for name, model in candidates.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = metrics
        trained_models[name] = model
        print(f"  {name} -> {metrics}")

    # Pick best model by R2 score
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name} with metrics {results[best_name]}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.joblib"))

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    print(f"\nSaved best model, scaler, and feature list to: {MODEL_DIR}")


if __name__ == "__main__":
    main()

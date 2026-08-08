"""
generate_data.py
-----------------
Creates a synthetic but realistic student performance dataset and
saves it to data/student_data.csv.

Features:
    study_hours_per_week   - hours spent studying per week
    attendance_percentage  - class attendance percentage
    previous_grade         - grade obtained in the previous term (0-100)
    assignments_completed  - percentage of assignments completed
    sleep_hours            - average hours of sleep per night
    extracurricular_hours  - hours per week spent on extracurricular activities
    parental_support       - categorical: Low / Medium / High
    internet_access        - categorical: Yes / No
    study_group             - categorical: Yes / No (participates in a study group)

Target:
    final_grade             - final grade (0-100), the value we want to predict
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
N_STUDENTS = 1500

np.random.seed(RANDOM_SEED)


def generate_dataset(n_students: int = N_STUDENTS) -> pd.DataFrame:
    study_hours = np.clip(np.random.normal(12, 5, n_students), 0, 40)
    attendance = np.clip(np.random.normal(85, 10, n_students), 40, 100)
    previous_grade = np.clip(np.random.normal(70, 12, n_students), 30, 100)
    assignments_completed = np.clip(np.random.normal(80, 15, n_students), 0, 100)
    sleep_hours = np.clip(np.random.normal(7, 1.3, n_students), 3, 10)
    extracurricular_hours = np.clip(np.random.exponential(3, n_students), 0, 20)

    parental_support = np.random.choice(
        ["Low", "Medium", "High"], size=n_students, p=[0.25, 0.45, 0.30]
    )
    internet_access = np.random.choice(
        ["Yes", "No"], size=n_students, p=[0.85, 0.15]
    )
    study_group = np.random.choice(
        ["Yes", "No"], size=n_students, p=[0.4, 0.6]
    )

    # Encode categorical effects numerically to build a believable target
    support_effect = pd.Series(parental_support).map(
        {"Low": -3, "Medium": 0, "High": 4}
    ).values
    internet_effect = pd.Series(internet_access).map({"Yes": 2, "No": -4}).values
    group_effect = pd.Series(study_group).map({"Yes": 3, "No": 0}).values

    # Weighted formula + noise to build a realistic final grade.
    # Base grade centers around previous_grade and attendance, then
    # shifts up/down based on habits and support factors.
    final_grade = (
        5.0
        + 0.50 * previous_grade
        + 0.15 * attendance
        + 0.60 * study_hours
        + 0.08 * assignments_completed
        + 0.80 * sleep_hours
        - 0.30 * extracurricular_hours
        + support_effect
        + internet_effect
        + group_effect
        + np.random.normal(0, 7, n_students)  # random noise
    )

    # Clip into a believable 0-100 grade band
    final_grade = np.clip(final_grade, 0, 100)

    df = pd.DataFrame({
        "study_hours_per_week": np.round(study_hours, 1),
        "attendance_percentage": np.round(attendance, 1),
        "previous_grade": np.round(previous_grade, 1),
        "assignments_completed": np.round(assignments_completed, 1),
        "sleep_hours": np.round(sleep_hours, 1),
        "extracurricular_hours": np.round(extracurricular_hours, 1),
        "parental_support": parental_support,
        "internet_access": internet_access,
        "study_group": study_group,
        "final_grade": np.round(final_grade, 1),
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "student_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} student records -> {out_path}")
    print(df.head())

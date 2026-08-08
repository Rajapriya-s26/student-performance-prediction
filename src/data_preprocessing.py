"""
data_preprocessing.py
----------------------
Handles loading, cleaning, encoding, and splitting the student
performance dataset for model training/inference.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CATEGORICAL_COLS = ["parental_support", "internet_access", "study_group"]
NUMERIC_COLS = [
    "study_hours_per_week",
    "attendance_percentage",
    "previous_grade",
    "assignments_completed",
    "sleep_hours",
    "extracurricular_hours",
]
TARGET_COL = "final_grade"


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates and rows with missing values."""
    df = df.drop_duplicates()
    df = df.dropna()
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    return df_encoded


def split_and_scale(df_encoded: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Split into train/test sets and scale numeric features.
    Returns X_train, X_test, y_train, y_test, scaler, feature_columns
    """
    X = df_encoded.drop(columns=[TARGET_COL])
    y = df_encoded[TARGET_COL]

    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_columns


def preprocess_pipeline(csv_path: str, test_size: float = 0.2, random_state: int = 42):
    """Full pipeline: load -> clean -> encode -> split -> scale."""
    df = load_data(csv_path)
    df = clean_data(df)
    df_encoded = encode_features(df)
    return split_and_scale(df_encoded, test_size=test_size, random_state=random_state)

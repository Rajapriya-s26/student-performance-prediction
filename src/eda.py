"""
eda.py
------
Quick exploratory data analysis: correlation heatmap and feature vs.
final_grade scatter plots. Saves images to the notebooks/ folder.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "student_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "..", "notebooks")


def main():
    df = pd.read_csv(DATA_PATH)
    os.makedirs(OUT_DIR, exist_ok=True)

    numeric_df = df.select_dtypes(include="number")

    # Correlation heatmap
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)

    # Scatter: study hours vs final grade
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df["study_hours_per_week"], df["final_grade"], alpha=0.4, s=15)
    ax.set_xlabel("Study Hours per Week")
    ax.set_ylabel("Final Grade")
    ax.set_title("Study Hours vs Final Grade")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "study_hours_vs_grade.png"), dpi=150)
    plt.close(fig)

    print(f"Saved plots to {OUT_DIR}")


if __name__ == "__main__":
    main()

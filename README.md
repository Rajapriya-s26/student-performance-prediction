# Student Performance Prediction System

A machine learning project that predicts a student's **final grade (0-100)**
based on study habits, attendance, prior performance, and lifestyle factors.

## Project Structure

```
student_performance_prediction/
├── data/
│   └── student_data.csv        # Generated dataset (created by generate_data.py)
├── src/
│   ├── generate_data.py        # Creates the synthetic dataset
│   ├── data_preprocessing.py   # Cleaning, encoding, train/test split, scaling
│   ├── train_model.py          # Trains & compares models, saves the best one
│   ├── predict.py              # Load model + predict on new student data
│   └── eda.py                  # Exploratory analysis, saves plots
├── models/                     # Saved model, scaler, feature list, metrics
├── notebooks/                  # Saved EDA plots
├── app.py                      # Flask REST API for predictions
├── requirements.txt
└── README.md
```

## Features Used

| Feature                  | Description                                  |
|---------------------------|-----------------------------------------------|
| study_hours_per_week      | Hours spent studying per week                |
| attendance_percentage     | Class attendance %                           |
| previous_grade            | Grade from the previous term (0-100)         |
| assignments_completed     | % of assignments completed                   |
| sleep_hours                | Average nightly sleep hours                  |
| extracurricular_hours     | Hours/week on extracurricular activities     |
| parental_support           | Low / Medium / High                          |
| internet_access            | Yes / No                                     |
| study_group                 | Whether student is in a study group (Yes/No) |

**Target:** `final_grade` (0–100)

## Setup

```bash
cd student_performance_prediction
pip install -r requirements.txt
```

## Usage

### 1. Generate the dataset
```bash
python src/generate_data.py
```

### 2. (Optional) Explore the data
```bash
python src/eda.py
```
Saves a correlation heatmap and scatter plot to `notebooks/`.

### 3. Train the model
```bash
cd src
python train_model.py
```
This trains Linear Regression, Random Forest, and Gradient Boosting models,
compares them on MAE / RMSE / R², and saves the best-performing model to
`models/best_model.joblib` (along with the scaler and feature list).

### 4. Make a prediction (command line)
```bash
python src/predict.py
```
Or import it in your own code:
```python
from src.predict import predict_student

student = {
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
print(predict_student(student))
```

### 5. Serve predictions via API
```bash
python app.py
```
Then:
```bash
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
```

## Notes

- The dataset is **synthetically generated** for demonstration. Swap
  `data/student_data.csv` with real student records (keeping the same
  column names) to use real data — no other code changes needed.
- `train_model.py` automatically picks the best model by R² score; feel
  free to add more algorithms (e.g. XGBoost) to the `candidates` dict.

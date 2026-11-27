"""
Student Academic Performance & Attendance Analyzer
AIA College Project | Python | Supervised Learning | Regression & Attendance Analytics
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.attendance_analyzer import analyze_attendance_tiers, flag_at_risk_students


DATA_PATH = os.path.join("data", "student_academic_attendance.csv")
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"
RANDOM_STATE = 42


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the Student Academic Performance & Attendance Analyzer dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset file not found at {path}. Ensure data/student_academic_attendance.csv exists."
        )
    return pd.read_csv(path)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load & inspect raw records
    raw_df = load_dataset()
    initial_rows = int(len(raw_df))
    missing_count = int(raw_df.isna().sum().sum())
    duplicate_count = int(raw_df.duplicated().sum())

    # 2. Remove exact duplicate rows
    df = raw_df.drop_duplicates().reset_index(drop=True)

    quality_report = {
        "project": "Student Academic Performance & Attendance Analyzer",
        "dataset_path": DATA_PATH,
        "initial_records": initial_rows,
        "total_columns": int(df.shape[1]),
        "exact_duplicates_removed": duplicate_count,
        "clean_records": int(len(df)),
        "missing_values_detected": missing_count,
        "excluded_identifier_columns": ["student_id"],
        "excluded_leakage_columns": ["internal_quiz_score", "midterm_exam_score"],
        "target_column": "final_exam_score",
        "primary_attendance_feature": "attendance_percentage",
    }
    with open(os.path.join(OUTPUT_DIR, "data_quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    # 3. Attendance vs Academic Performance Tier Analysis
    tier_summary = analyze_attendance_tiers(df)
    tier_summary.to_csv(os.path.join(OUTPUT_DIR, "attendance_tier_summary.csv"), index=False)

    # 4. Visualizations: Attendance Impact & Numeric Correlation Heatmap
    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="attendance_percentage",
        y="final_exam_score",
        scatter_kws={"alpha": 0.45, "color": "#2b5c8f"},
        line_kws={"color": "#d95f02", "linewidth": 2},
    )
    plt.axvline(75.0, color="#b2182b", linestyle="--", linewidth=1.3, label="75% Minimum Attendance Threshold")
    plt.xlabel("Attendance Percentage (%)")
    plt.ylabel("Final Exam Score (0-100)")
    plt.title("Attendance Percentage vs Final Exam Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "attendance_vs_performance.png"), dpi=150)
    plt.close()

    numeric_cols_all = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(12, 9))
    sns.heatmap(numeric_cols_all.corr(), annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5)
    plt.title("Correlation Heatmap - Attendance & Academic Features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    # 5. Exclude student_id, internal_quiz_score, midterm_exam_score, and target final_exam_score
    excluded_cols = ["student_id", "internal_quiz_score", "midterm_exam_score", "final_exam_score"]
    feature_cols = [c for c in df.columns if c not in excluded_cols]

    X = df[feature_cols]
    y = df["final_exam_score"]

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # 6. 80% Train / 20% Test Split (retaining test metadata for advisor risk report)
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.20, random_state=RANDOM_STATE
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    test_meta_df = df.loc[test_idx].reset_index(drop=True)

    # 7. Preprocessing Pipeline (fitted on training data only)
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    # 8. Algorithms Compared
    candidates = {
        "Dummy Regressor (mean baseline)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_records = []
    trained_models = {}

    for model_name, regressor in candidates.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        cv_mae = -cv_scores["test_score"]

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        test_mae = float(mean_absolute_error(y_test, y_pred))
        test_rmse = float(root_mean_squared_error(y_test, y_pred))
        test_r2 = float(r2_score(y_test, y_pred))

        trained_models[model_name] = (pipeline, y_pred)
        comparison_records.append(
            {
                "Model": model_name,
                "CV_MAE_Mean": round(float(cv_mae.mean()), 4),
                "CV_MAE_Std": round(float(cv_mae.std()), 4),
                "Test_MAE": round(test_mae, 4),
                "Test_RMSE": round(test_rmse, 4),
                "Test_R2": round(test_r2, 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_records).sort_values("Test_MAE").reset_index(drop=True)
    comparison_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    best_model_name = comparison_df.loc[0, "Model"]
    best_pipeline, best_predictions = trained_models[best_model_name]

    # Save best model artifact
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "best_model.joblib"))

    # Save test predictions + student attendance advisor risk flags
    advisor_report = flag_at_risk_students(test_meta_df, best_predictions)
    advisor_report.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)

    # Save evaluation summary JSON
    summary_payload = {
        "project": "Student Academic Performance & Attendance Analyzer",
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "cross_validation_folds": 5,
        "selection_metric": "Lowest held-out test MAE",
        "selected_best_model": best_model_name,
        "best_model_metrics": comparison_df.iloc[0].to_dict(),
        "model_comparison": comparison_records,
    }
    with open(os.path.join(OUTPUT_DIR, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Plot 3: Model Comparison Bar Chart
    plt.figure(figsize=(10, 5))
    sns.barplot(data=comparison_df, x="Test_MAE", y="Model", palette="mako")
    plt.xlabel("Held-out Test MAE (Score Points out of 100)")
    plt.ylabel("")
    plt.title("Model Comparison - Held-out Test MAE (Lower is Better)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # Plot 4: Actual vs Predicted Final Exam Score
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.72, color="#1b7837", edgecolors="k", linewidth=0.4)
    plt.plot([15, 100], [15, 100], "r--", linewidth=1.5, label="Ideal Prediction")
    plt.xlabel("Actual Final Exam Score (0-100)")
    plt.ylabel("Predicted Final Exam Score (0-100)")
    plt.title(f"Actual vs Predicted Score ({best_model_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    print("=== Student Academic Performance & Attendance Analyzer ===")
    print(f"Selected Best Model: {best_model_name}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()




















## 10. Dataset & methodology citation

* **Dataset:** Original Academic & Attendance Benchmark Dataset (`data/student_academic_attendance.csv`, v1.0, 2026) created for the *Student Academic Performance & Attendance Analyzer* project.
* **Software & Evaluation Stack:** Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
* **Usage Terms:** Open for academic, educational, and portfolio demonstration purposes. Cite the repository when reusing the code or benchmark dataset.

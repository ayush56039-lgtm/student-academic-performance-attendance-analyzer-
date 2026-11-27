# Student Academic Performance & Attendance Analyzer

**AIA College Project | Python | Supervised Learning | Regression & Attendance Analytics**

---

## 1. Project overview

This project estimates a student's final semester exam score (`final_exam_score`, on a `0–100` scale) and evaluates attendance regularity (`attendance_percentage`, `lectures_attended`, `late_arrivals`, `medical_leaves`) alongside study habits, assignment completion, lab participation, and campus commute attributes.

**Important modelling decision:** `internal_quiz_score` and `midterm_exam_score` (earlier-period internal assessment scores) are excluded from the predictor variables. While strongly correlated with `final_exam_score`, including them would leak prior examination performance into the prediction. Instead, this project models final academic outcomes purely from attendance behavior, study habits, and non-exam student attributes, while also generating early-warning advisor flags for students falling below the 75% attendance threshold.

---

## 2. Dataset

* **Name:** Student Academic Performance & Attendance Analyzer Dataset (`student_academic_attendance.csv`)
* **Type:** Structured Academic & Attendance Records (Synthetic Institutional Benchmark Dataset created for this project)
* **Observations & Schema:** 650 student records across 22 columns (including `attendance_percentage`, `lectures_attended`, `total_lectures_held`, `weekly_self_study_hrs`, `assignment_completion_pct`, and target `final_exam_score`)
* **File:** `data/student_academic_attendance.csv`
* **Separator:** comma (`,`)
* **Target:** `final_exam_score` (continuous score on a `0–100` scale)

The dataset is bundled directly inside `data/student_academic_attendance.csv` so the pipeline executes immediately offline without external download failures.

---

## 3. Algorithms compared

* Dummy Regressor (mean baseline)
* Linear Regression
* Ridge Regression
* Random Forest Regressor
* Extra Trees Regressor
* HistGradientBoosting Regressor

The best model is selected strictly by the lowest held-out test MAE. Ensemble tree models and regularized linear models are evaluated side-by-side without assuming a winner in advance: actual cross-validation and held-out test metrics determine the selected model.

---

## 4. Preprocessing

* Check missing values and exact duplicate rows (`outputs/data_quality_report.json`).
* Remove exact duplicate records before splitting.
* Numeric features (`attendance_percentage`, `weekly_self_study_hrs`, `assignment_completion_pct`, `commute_minutes`, etc.): median imputation and z-score standardisation.
* Categorical features (`department`, `gender`, `residence_type`, `extracurricular`, `internet_access`): most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`).
* Preprocessing is encapsulated inside an `sklearn` `Pipeline` and fitted exclusively on the training partition to prevent data leakage.
* Correlation heatmap (`outputs/correlation_heatmap.png`) and attendance regression plot (`outputs/attendance_vs_performance.png`) are generated during execution.
* `student_id`, `internal_quiz_score`, `midterm_exam_score`, and target `final_exam_score` are excluded from model input features.

---

## 5. Train/test split and metrics

* 80% training (520 students) / 20% testing (130 students)
* Fixed `random_state=42` for full reproducibility
* Five-fold shuffled cross-validation (`KFold(n_splits=5)`) on training data
* Metrics: MAE, RMSE, and $R^2$ on the held-out test set; 5-fold CV MAE mean and standard deviation

MAE and RMSE are measured in exam score points (out of 100). Lower MAE and RMSE indicate higher accuracy; higher $R^2$ indicates stronger variance explained.

---

## 6. Setup and execution

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

Running `python main.py` reads `data/student_academic_attendance.csv`, runs attendance tier diagnostics, trains and evaluates all 6 regressors, and writes all reports, charts, and the serialized model to `outputs/` and `models/`.

---

## 7. Generated files

After running `python main.py`:

* `outputs/model_comparison.csv`
* `outputs/evaluation_summary.json`
* `outputs/data_quality_report.json`
* `outputs/attendance_tier_summary.csv`
* `outputs/test_predictions.csv`
* `outputs/attendance_vs_performance.png`
* `outputs/correlation_heatmap.png`
* `outputs/model_comparison.png`
* `outputs/actual_vs_predicted.png`
* `models/best_model.joblib`

### Actual Evaluation Results (`python main.py`)

**Selected Best Model:** `Linear Regression`

| Model | CV MAE Mean | CV MAE Std | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 3.4255 | 0.1760 | 3.5710 | 4.4770 | 0.7797 |
| Ridge Regression | 3.4182 | 0.1815 | 3.5817 | 4.4835 | 0.7790 |
| Random Forest Regressor | 4.2037 | 0.3666 | 3.6265 | 4.4966 | 0.7777 |
| Extra Trees Regressor | 4.1728 | 0.2836 | 3.6350 | 4.5802 | 0.7694 |
| HistGradientBoosting Regressor | 4.0626 | 0.3270 | 3.8756 | 4.7973 | 0.7470 |
| Dummy Regressor (mean baseline) | 7.9654 | 0.5289 | 7.8594 | 9.6644 | -0.0266 |

### Attendance Tier vs Academic Performance Summary

| Attendance Tier | Students | Avg Attendance (%) | Avg Study Hrs/Wk | Mean Final Score | Median Score | Pass Rate (≥40) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Critical (<65% Attendance - Debarment Risk) | 66 | 58.25% | 11.12 | 66.10 | 65.15 | 100.0% |
| Warning (65%-74.9% Attendance - Condonation Zone) | 127 | 70.62% | 11.59 | 74.80 | 74.90 | 100.0% |
| Satisfactory (75%-84.9% Attendance - Eligible) | 181 | 79.67% | 11.49 | 79.95 | 80.10 | 100.0% |
| Exemplary (85%-100% Attendance - High Regularity) | 276 | 92.17% | 11.43 | 87.97 | 88.00 | 100.0% |

---

## 8. GitHub submission

1. Create a new public repository named `student-academic-performance-attendance-analyzer`.
2. Upload the complete project folder (`main.py`, `src/`, `data/`, `outputs/`, `models/`, `README.md`, `requirements.txt`, and `.gitignore`).
3. Do not upload `.venv/`, `__pycache__/`, or local environment secrets.
4. Keep the dataset documentation and generated evaluation tables in `README.md` so reviewers can inspect results directly on GitHub.
5. Verify that all charts inside `outputs/` render properly in the repository preview.

---

## 9. Limitations and responsible use

* The dataset represents a structured institutional benchmark sample (650 student records); model weights should be recalibrated on local college ERP/LMS attendance logs before institutional deployment.
* Predicted exam scores and advisor risk flags (`outputs/test_predictions.csv`) are decision-support estimates, not official grades or automated disciplinary actions.
* Statistical correlation between attendance percentage and exam scores does not imply causation in isolation.
* Attributes such as commute distance or internet access can reflect socioeconomic constraints; predictions should only be used to offer academic mentoring and support, never to penalize students.
* A single 80/20 holdout split is an internal benchmark rather than a multi-semester longitudinal validation study.

---

## 10. Dataset & methodology citation

* **Dataset:** Original Academic & Attendance Benchmark Dataset (`data/student_academic_attendance.csv`, v1.0, 2026) created for the *Student Academic Performance & Attendance Analyzer* project.
* **Software & Evaluation Stack:** Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
* **Usage Terms:** Open for academic, educational, and portfolio demonstration purposes. Cite the repository when reusing the code or benchmark dataset.

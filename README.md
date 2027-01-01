# Cardiovascular Disease Prediction using Machine Learning

## Project Overview

This project performs exploratory data analysis (EDA), compares **six** scikit-learn classification models with leakage-free Stratified K-Fold cross-validation, extracts feature importances, and supports standalone risk scoring from saved model bundles.

---

## Dataset Description

The semicolon-delimited dataset (`cardio_train.csv`) contains **70,000** patient records and **13** columns:

| Feature | Description |
| :--- | :--- |
| `age` | Age in days *(converted to `age_years` during preprocessing)* |
| `gender` | Gender (`1`: Female, `2`: Male) |
| `height` | Height in cm |
| `weight` | Weight in kg |
| `ap_hi` → `systolic` | Systolic blood pressure (mmHg) |
| `ap_lo` → `diastolic` | Diastolic blood pressure (mmHg) |
| `cholesterol` | Cholesterol level (`1`: Normal, `2`: Above Normal, `3`: Well Above Normal) |
| `gluc` | Glucose level (`1`: Normal, `2`: Above Normal, `3`: Well Above Normal) |
| `smoke` | Smoking (`0`: No, `1`: Yes) |
| `alco` | Alcohol intake (`0`: No, `1`: Yes) |
| `active` | Physical activity (`0`: No, `1`: Yes) |
| `cardio` | Target variable (`0`: No Disease, `1`: Disease) |

### Data Cleaning & Feature Engineering Performed

1. Validates non-null binary `cardio` labels (`0`/`1`) and drops the non-predictive `id` column.
2. Removes **24** exact duplicate records *before* rounding age to years (preserving distinct patients who share the same integer age).
3. Computes `age_years = round(age / 365)` and drops raw `age` to remove collinearity.
4. Renames `ap_hi` → `systolic` and `ap_lo` → `diastolic`.
5. Removes **1,289** rows with physically impossible blood pressure readings (`systolic <= 0`, `diastolic <= 0`, `systolic < diastolic`, `systolic > 300`, or `diastolic > 200`) and **34** rows with implausible height/weight (`height < 100` or `> 220`, `weight < 30` or `> 200`), leaving **68,653** clean records. *(Pass `--keep-invalid-bp` to disable outlier filtering.)*
6. Derives clinical features **`bmi`** (`weight / (height / 100)^2`) and **`pulse_pressure`** (`systolic - diastolic`).

---

## Machine Learning Models Implemented

- **Hist Gradient Boosting Classifier** (`max_iter=200, max_depth=5, learning_rate=0.05, l2_regularization=1.0`)
- **Random Forest Classifier** (`n_estimators=100, max_depth=12, min_samples_leaf=5`)
- **Decision Tree Classifier** (`max_depth=8, min_samples_leaf=10`)
- **Logistic Regression** (`solver="liblinear"`)
- **Support Vector Machine (SVM)** (bounded to 15,000 training samples by default for runtime; override with `--svm-max-train 0` for the full split; CV skipped when capped)
- **K-Nearest Neighbors (KNN)**

---

## Measured Results

Running `python cardio_trained_model.py` on `cardio_train.csv` (68,653 cleaned rows, 13 features including `bmi` and `pulse_pressure`, stratified 80/20 split, 5-fold Stratified CV on `X_train`, `random_state=42`, median imputation + `StandardScaler` fit strictly inside each fold/split):

| Model | Train Samples | Accuracy | Precision | Recall | F1 Score | Holdout AUC | 5-Fold CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hist Gradient Boosting** *(selected)* | 54,922 | 0.7336 | 0.7567 | 0.6803 | **0.7165** | **0.8013** | **0.8009 ± 0.0037** |
| Random Forest | 54,922 | **0.7343** | **0.7614** | 0.6741 | 0.7151 | 0.8002 | 0.7999 ± 0.0037 |
| Logistic Regression | 54,922 | 0.7259 | 0.7540 | 0.6622 | 0.7051 | 0.7912 | 0.7910 ± 0.0037 |
| Decision Tree | 54,922 | 0.7283 | 0.7430 | **0.6893** | 0.7151 | 0.7914 | 0.7908 ± 0.0038 |
| K-Nearest Neighbor (KNN) | 54,922 | 0.6963 | 0.6993 | 0.6775 | 0.6882 | 0.7449 | 0.7445 ± 0.0012 |
| Support Vector Machine (SVM) | 15,000 | 0.7290 | 0.7527 | 0.6737 | 0.7110 | 0.7869 | — *(capped)* |

Top permutation-importance features for the selected `Hist Gradient Boosting` model (`outputs/feature_importance.csv`): `systolic` (`0.1869`), `age_years` (`0.0375`), `cholesterol` (`0.0314`), `bmi` (`0.0022`), `diastolic` (`0.0020`).

---

## How to Run

### 1. Clone and install dependencies

```bash
git clone https://github.com/Ajju1202/Cardio_trained_Model.git
cd Cardio_trained_Model
pip install -r requirements.txt
```

### 2. Run the training pipeline

```bash
python cardio_trained_model.py
```

By default, charts, artifacts, and CSV summaries are saved headlessly to `outputs/`:

- `outputs/eda_overview.png`
- `outputs/correlation_matrix.png`
- `outputs/roc_curves.png`
- `outputs/best_model_confusion_matrix.png`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.png`
- `outputs/model_comparison.csv`
- `outputs/sample_predictions.csv`
- `outputs/best_model.joblib`
- `outputs/run_metadata.json`

Optional CLI flags:

```bash
python cardio_trained_model.py \
  --data-csv cardio_train.csv \
  --output-dir outputs \
  --test-size 0.2 \
  --cv-folds 5 \
  --random-state 42 \
  --svm-max-train 15000
```

Score raw or preprocessed patient records using a saved model bundle without retraining:

```bash
python cardio_trained_model.py \
  --predict-csv cardio_train.csv \
  --model-bundle outputs/best_model.joblib \
  --output-csv outputs/scored_patients.csv \
  --sep ";"
```

Add `--keep-invalid-bp`, `--skip-plots`, or `--show` as needed.

---

## Running Tests & Lint

```bash
pip install pytest ruff
python -m py_compile cardio_trained_model.py tests/test_cardio.py
ruff check cardio_trained_model.py tests/test_cardio.py
pytest -v
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml   # GitHub Actions syntax, lint, and test workflow
├── tests/test_cardio.py       # Offline pytest unit and smoke tests
├── cardio_trained_model.py    # Modular cleaning, EDA, training, and scoring CLI
├── cardio_train.csv           # Semicolon-delimited patient dataset
├── requirements.txt           # Runtime Python dependencies
├── pyproject.toml             # pytest and ruff configuration
├── .gitignore                 # Excludes caches, virtualenvs, secrets, and outputs/
├── LICENSE
└── README.md
```

---

## License

See [LICENSE](LICENSE) for details.

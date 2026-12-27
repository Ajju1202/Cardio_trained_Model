# Cardiovascular Disease Prediction using Machine Learning

## Project Overview

This project performs exploratory data analysis (EDA) and compares five scikit-learn classification models to predict cardiovascular disease using patient demographic, clinical, and lifestyle attributes.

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

1. Drops the non-predictive `id` column.
2. Removes **24** exact duplicate records *before* rounding age to years (preserving distinct patients who share the same integer age).
3. Computes `age_years = round(age / 365)` and drops raw `age` to remove collinearity.
4. Renames `ap_hi` → `systolic` and `ap_lo` → `diastolic`.
5. Removes **1,289** rows with physically impossible blood pressure readings (`systolic <= 0`, `diastolic <= 0`, `systolic < diastolic`, `systolic > 300`, or `diastolic > 200`) and **34** rows with implausible height/weight (`height < 100` or `> 220`, `weight < 30` or `> 200`), leaving **68,653** clean records. *(Pass `--keep-invalid-bp` to disable outlier filtering.)*
6. Derives clinical features **`bmi`** (`weight / (height / 100)^2`) and **`pulse_pressure`** (`systolic - diastolic`).

---

## Machine Learning Models Implemented

- **Random Forest Classifier** (`n_estimators=100, max_depth=12, min_samples_leaf=5`)
- **Decision Tree Classifier** (`max_depth=8, min_samples_leaf=10`)
- **Logistic Regression** (`solver="liblinear"`)
- **Support Vector Machine (SVM)** (bounded to 15,000 training samples by default for runtime; override with `--svm-max-train 0` for the full split)
- **K-Nearest Neighbors (KNN)**

---

## Measured Results

Running `python cardio_trained_model.py` on `cardio_train.csv` (68,653 cleaned rows, 13 features including `bmi` and `pulse_pressure`, stratified 80/20 split, `random_state=42`, median imputation + `StandardScaler` fit strictly on `X_train`):

| Model | Train Samples | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(best ROC-AUC)* | 54,922 | **0.7343** | **0.7614** | 0.6741 | **0.7151** | **0.8002** |
| Decision Tree | 54,922 | 0.7283 | 0.7430 | **0.6893** | **0.7151** | 0.7914 |
| Logistic Regression | 54,922 | 0.7259 | 0.7540 | 0.6622 | 0.7051 | 0.7912 |
| Support Vector Machine (SVM) | 15,000 | 0.7290 | 0.7527 | 0.6737 | 0.7110 | 0.7869 |
| K-Nearest Neighbor (KNN) | 54,922 | 0.6963 | 0.6993 | 0.6775 | 0.6882 | 0.7449 |

*(Regularizing the tree models raised Random Forest from `0.7607` → `0.8002` ROC-AUC and Decision Tree from `0.6341` → `0.7914` ROC-AUC compared to the unregularized baseline.)*

---

## How to Run

### 1. Clone and install dependencies

```bash
git clone https://github.com/Ajju1202/Cardio_trained_Model.git
cd Cardio_trained_Model
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python cardio_trained_model.py
```

By default, charts, artifacts, and CSV summaries are saved headlessly to `outputs/`:

- `outputs/eda_overview.png`
- `outputs/correlation_matrix.png`
- `outputs/roc_curves.png`
- `outputs/best_model_confusion_matrix.png`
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
  --random-state 42 \
  --svm-max-train 15000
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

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

### Data Cleaning Performed

1. Drops the non-predictive `id` column.
2. Removes **24** exact duplicate records *before* rounding age to years (preserving distinct patients who share the same integer age).
3. Computes `age_years = round(age / 365)` and drops raw `age` to remove collinearity.
4. Renames `ap_hi` → `systolic` and `ap_lo` → `diastolic`.
5. Removes **1,289** rows with physically impossible blood pressure readings (`systolic <= 0`, `diastolic <= 0`, `systolic < diastolic`, `systolic > 300`, or `diastolic > 200`), leaving **68,687** clean records. *(Pass `--keep-invalid-bp` to disable filtering.)*

---

## Machine Learning Models Implemented

- Logistic Regression (`solver="liblinear"`)
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier
- Random Forest Classifier (`n_estimators=100`)
- Support Vector Machine (SVM, bounded to 15,000 training samples by default for runtime; override with `--svm-max-train 0` for the full split)

---

## Measured Results

Running `python cardio_trained_model.py` on `cardio_train.csv` (68,687 cleaned rows, stratified 80/20 split, `random_state=42`, `StandardScaler` fit strictly on `X_train`):

| Model | Train Samples | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(best ROC-AUC)* | 54,949 | 0.7261 | 0.7553 | 0.6603 | 0.7046 | **0.7898** |
| Support Vector Machine (SVM) | 15,000 | **0.7337** | **0.7578** | 0.6785 | **0.7160** | 0.7886 |
| Random Forest | 54,949 | 0.7024 | 0.7016 | **0.6935** | 0.6975 | 0.7607 |
| K-Nearest Neighbor (KNN) | 54,949 | 0.6957 | 0.6990 | 0.6763 | 0.6875 | 0.7434 |
| Decision Tree | 54,949 | 0.6330 | 0.6342 | 0.6100 | 0.6219 | 0.6341 |

All five models predicted `Low Risk` for the lower-risk sample patient profile and `High Risk` for the higher-risk sample patient profile.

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

By default, charts and CSV summaries are saved headlessly to `outputs/`:

- `outputs/eda_overview.png`
- `outputs/correlation_matrix.png`
- `outputs/model_comparison.csv`
- `outputs/sample_predictions.csv`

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

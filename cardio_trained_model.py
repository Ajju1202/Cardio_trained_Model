"""Cardiovascular Disease Prediction Pipeline.

Loads patient clinical/lifestyle records, performs reproducible cleaning and
clinical feature engineering (BMI, pulse pressure), evaluates six scikit-learn
classifiers with leakage-free Stratified K-Fold CV, extracts feature
importances, generates EDA/evaluation visuals, persists the best model bundle,
and supports standalone scoring via `--predict-csv`.

Usage:
    python cardio_trained_model.py --data-csv cardio_train.csv
    python cardio_trained_model.py --predict-csv new_patients.csv --model-bundle outputs/best_model.joblib
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_CSV = BASE_DIR / "cardio_train.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
TARGET_COL = "cardio"

RAW_REQUIRED_COLUMNS: list[str] = [
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    TARGET_COL,
]

BASE_FEATURE_COLUMNS: list[str] = [
    "age_years",
    "gender",
    "height",
    "weight",
    "systolic",
    "diastolic",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]

FEATURE_COLUMNS: list[str] = [
    *BASE_FEATURE_COLUMNS,
    "bmi",
    "pulse_pressure",
]


def _get_pyplot(no_show: bool):
    """Import and return pyplot, forcing a non-interactive backend when saving only."""
    if no_show and matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def add_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add BMI and pulse pressure features safely from height, weight, and blood pressure."""
    enriched = df.copy()
    height_m = enriched["height"].where(enriched["height"] > 0) / 100.0
    enriched["bmi"] = (enriched["weight"] / (height_m**2)).round(2)
    enriched["pulse_pressure"] = enriched["systolic"] - enriched["diastolic"]
    return enriched


def load_dataset(csv_path: Path = DEFAULT_DATA_CSV) -> pd.DataFrame:
    """Load and validate the semicolon-delimited cardiovascular dataset."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, sep=";")
    if df.empty:
        raise ValueError(f"Dataset '{csv_path}' is empty.")

    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET_COL].isna().any():
        raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

    target_values = set(df[TARGET_COL].unique().tolist())
    if not target_values.issubset({0, 1}) or not target_values:
        raise ValueError(f"Expected binary target '{TARGET_COL}' in {{0, 1}}, got {sorted(target_values)}")

    LOGGER.info("Loaded raw dataset: %d rows, %d cols", *df.shape)
    return df


def preprocess_dataset(
    df: pd.DataFrame,
    drop_invalid_bp: bool = True,
    drop_duplicates: bool = True,
    drop_invalid_body_metrics: bool = True,
) -> pd.DataFrame:
    """Clean patient records, rename BP columns, derive clinical features, and drop outliers.

    Deduplicates before converting raw age (days) to integer age_years so distinct
    patients sharing the same integer age are preserved.
    """
    cleaned = df.copy()
    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().copy()
        LOGGER.info("Removed %d exact duplicate rows", before - len(cleaned))

    cleaned["age_years"] = (cleaned["age"] / 365.0).round().astype(int)
    cleaned = cleaned.drop(columns=["age"])
    cleaned = cleaned.rename(columns={"ap_hi": "systolic", "ap_lo": "diastolic"})

    if drop_invalid_bp:
        valid_bp = (
            (cleaned["systolic"] > 0)
            & (cleaned["diastolic"] > 0)
            & (cleaned["systolic"] >= cleaned["diastolic"])
            & (cleaned["systolic"] <= 300)
            & (cleaned["diastolic"] <= 200)
        )
        dropped_bp = int((~valid_bp).sum())
        cleaned = cleaned.loc[valid_bp].copy()
        LOGGER.info("Removed %d rows with invalid blood pressure readings", dropped_bp)

    if drop_invalid_body_metrics:
        valid_body = (
            (cleaned["height"] >= 100)
            & (cleaned["height"] <= 220)
            & (cleaned["weight"] >= 30)
            & (cleaned["weight"] <= 200)
        )
        dropped_body = int((~valid_body).sum())
        cleaned = cleaned.loc[valid_body].copy()
        LOGGER.info("Removed %d rows with implausible height/weight readings", dropped_body)

    cleaned = add_clinical_features(cleaned)
    cleaned = cleaned.reset_index(drop=True)
    LOGGER.info("Preprocessed dataset shape: %d rows, %d cols", *cleaned.shape)
    return cleaned[[*FEATURE_COLUMNS, TARGET_COL]]


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, pd.Series, pd.Series, Pipeline]:
    """Split raw data first, then fit median imputation + StandardScaler strictly on X_train."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COL].astype(int)
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    preprocessor = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, preprocessor


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Initialize six classification models with regularization for tree/boosting models."""
    return {
        "Logistic Regression": LogisticRegression(solver="liblinear", random_state=random_state),
        "K-Nearest Neighbor (KNN)": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=random_state,
        ),
        "Support Vector Machine (SVM)": SVC(random_state=random_state),
    }


def _score_vector(model: Any, X_scaled: np.ndarray) -> np.ndarray:
    """Return continuous risk scores via predict_proba or decision_function."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X_scaled)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X_scaled), dtype=float)
    return np.asarray(model.predict(X_scaled), dtype=float)


def train_and_evaluate_models(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    random_state: int = 42,
    svm_max_train: int = 15000,
    X_train_raw: pd.DataFrame | None = None,
    cv_folds: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]], str]:
    """Train all candidate models, compute holdout + optional CV metrics, and pick the best."""
    if svm_max_train < 0:
        raise ValueError(f"svm_max_train must be >= 0, got {svm_max_train}")
    if cv_folds < 0 or cv_folds == 1:
        raise ValueError(f"cv_folds must be 0 or >= 2, got {cv_folds}")

    models = build_models(random_state=random_state)
    has_both_classes = len(np.unique(y_test)) == 2
    can_run_cv = (
        cv_folds >= 2
        and X_train_raw is not None
        and y_train.nunique() == 2
        and int(y_train.value_counts().min()) >= cv_folds
    )
    if cv_folds >= 2 and X_train_raw is not None and not can_run_cv:
        LOGGER.warning("Skipping %d-fold CV because minority class has fewer than %d samples.", cv_folds, cv_folds)

    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if can_run_cv else None
    results: list[dict[str, Any]] = []
    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, model in models.items():
        capped_svm = (
            name == "Support Vector Machine (SVM)"
            and svm_max_train > 0
            and len(X_train_scaled) > svm_max_train
        )
        if capped_svm:
            rng = np.random.RandomState(random_state)
            subset_idx = rng.choice(len(X_train_scaled), size=svm_max_train, replace=False)
            train_X = X_train_scaled[subset_idx]
            train_y = y_train.iloc[subset_idx]
            train_samples = svm_max_train
        else:
            train_X = X_train_scaled
            train_y = y_train
            train_samples = len(X_train_scaled)

        cv_mean = float("nan")
        cv_std = float("nan")
        if cv_splitter is not None and X_train_raw is not None:
            if capped_svm:
                LOGGER.info("Skipping %d-fold CV for capped %s (%d max train samples).", cv_folds, name, svm_max_train)
            else:
                cv_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clone(model))
                cv_scores = cross_val_score(cv_pipe, X_train_raw, y_train, cv=cv_splitter, scoring="roc_auc", n_jobs=-1)
                cv_mean = float(cv_scores.mean())
                cv_std = float(cv_scores.std())

        LOGGER.info("Training %s on %d samples...", name, train_samples)
        model.fit(train_X, train_y)
        y_pred = model.predict(X_test_scaled)
        y_score = _score_vector(model, X_test_scaled)
        outputs[name] = (y_pred, y_score)

        row: dict[str, Any] = {
            "Model": name,
            "Train_Samples": train_samples,
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "F1_Score": float(f1_score(y_test, y_pred, zero_division=0)),
            "ROC_AUC": float(roc_auc_score(y_test, y_score)) if has_both_classes else float("nan"),
        }
        if cv_folds >= 2 and X_train_raw is not None:
            row["CV_AUC_Mean"] = cv_mean
            row["CV_AUC_Std"] = cv_std
        results.append(row)

    sort_cols = (
        ["CV_AUC_Mean", "ROC_AUC", "Accuracy"]
        if cv_folds >= 2 and X_train_raw is not None
        else ["ROC_AUC", "Accuracy"]
    )
    comparison_df = pd.DataFrame(results).sort_values(
        by=sort_cols, ascending=False, na_position="last"
    ).reset_index(drop=True)
    best_model_name = str(comparison_df.loc[0, "Model"])
    return comparison_df, models, outputs, best_model_name


def generate_eda_plots(df: pd.DataFrame, output_dir: Path, no_show: bool = True) -> tuple[Path, Path]:
    """Generate and save exploratory overview and correlation matrix plots."""
    plt = _get_pyplot(no_show)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Cardiovascular Disease Dataset — EDA Overview", fontsize=15, fontweight="bold")

    sns.countplot(x=TARGET_COL, data=df, ax=axes[0, 0])
    axes[0, 0].set_title("Target Distribution (0: No Disease, 1: Disease)", fontweight="bold")

    sns.histplot(df["age_years"], bins=20, kde=True, ax=axes[0, 1])
    axes[0, 1].set_title("Age Distribution (Years)", fontweight="bold")
    axes[0, 1].set_xlabel("Age (Years)")

    sns.barplot(x="cholesterol", y=TARGET_COL, data=df, ax=axes[1, 0])
    axes[1, 0].set_title("Disease Rate by Cholesterol Level", fontweight="bold")

    axes[1, 1].hist(df["systolic"], bins=20, alpha=0.65, label="Systolic", edgecolor="black")
    axes[1, 1].hist(df["diastolic"], bins=20, alpha=0.65, label="Diastolic", edgecolor="black")
    axes[1, 1].set_title("Blood Pressure Distribution", fontweight="bold")
    axes[1, 1].set_xlabel("mmHg")
    axes[1, 1].legend()

    plt.tight_layout()
    eda_path = output_dir / "eda_overview.png"
    fig.savefig(eda_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix of Features", fontweight="bold")
    plt.tight_layout()
    corr_path = output_dir / "correlation_matrix.png"
    fig.savefig(corr_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return eda_path, corr_path


def generate_evaluation_plots(
    y_test: pd.Series,
    model_outputs: dict[str, tuple[np.ndarray, np.ndarray]],
    best_model_name: str,
    output_dir: Path,
    no_show: bool = True,
) -> tuple[Path, Path]:
    """Save ROC curve comparison and confusion matrix for the selected best model."""
    plt = _get_pyplot(no_show)
    y_arr = np.asarray(y_test)
    has_both_classes = len(np.unique(y_arr)) == 2

    fig, ax = plt.subplots(figsize=(8, 6))
    if has_both_classes:
        for name, (_, scores) in model_outputs.items():
            fpr, tpr, _ = roc_curve(y_arr, scores)
            auc = roc_auc_score(y_arr, scores)
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Cardiovascular Disease Models", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = output_dir / "roc_curves.png"
    fig.savefig(roc_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)

    best_pred, _ = model_outputs[best_model_name]
    cm = confusion_matrix(y_arr, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    cm_path = output_dir / "best_model_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return roc_path, cm_path


def build_sample_patients() -> pd.DataFrame:
    """Return two consistent sample patient profiles."""
    return pd.DataFrame(
        [
            {
                "Profile": "Lower-risk sample",
                "age_years": 50,
                "gender": 1,
                "height": 168,
                "weight": 62.0,
                "systolic": 110,
                "diastolic": 80,
                "cholesterol": 1,
                "gluc": 1,
                "smoke": 0,
                "alco": 0,
                "active": 1,
            },
            {
                "Profile": "Higher-risk sample",
                "age_years": 60,
                "gender": 2,
                "height": 175,
                "weight": 95.0,
                "systolic": 150,
                "diastolic": 100,
                "cholesterol": 3,
                "gluc": 1,
                "smoke": 0,
                "alco": 0,
                "active": 1,
            },
        ]
    )


def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    X_eval: np.ndarray | None = None,
    y_eval: pd.Series | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Extract ranked feature importance from tree, linear, or permutation-evaluated models."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_[0], dtype=float))
    elif X_eval is not None and y_eval is not None and len(np.unique(y_eval)) == 2:
        perm = permutation_importance(
            model,
            X_eval,
            y_eval,
            scoring="roc_auc",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        importances = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
    else:
        raise ValueError(f"Unsupported model type for feature importance: {type(model).__name__}")

    return (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def generate_feature_importance_plot(
    feature_imp_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path,
    no_show: bool = True,
) -> Path:
    """Save horizontal bar chart of ranked feature importances for the best model."""
    plt = _get_pyplot(no_show)
    plot_df = feature_imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(plot_df["Feature"], plot_df["Importance"], color="#2e86de")
    ax.set_title(f"Feature Importance — {best_model_name}", fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    imp_path = output_dir / "feature_importance.png"
    fig.savefig(imp_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return imp_path


def _prepare_inference_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Normalize raw or preprocessed patient records to match feature_columns."""
    prepared = df.copy()
    if "age_years" not in prepared.columns and "age" in prepared.columns:
        prepared["age_years"] = (prepared["age"] / 365.0).round().astype(int)
    if "systolic" not in prepared.columns and "ap_hi" in prepared.columns:
        prepared = prepared.rename(columns={"ap_hi": "systolic"})
    if "diastolic" not in prepared.columns and "ap_lo" in prepared.columns:
        prepared = prepared.rename(columns={"ap_lo": "diastolic"})

    if ("bmi" not in prepared.columns or "pulse_pressure" not in prepared.columns) and {
        "height",
        "weight",
        "systolic",
        "diastolic",
    }.issubset(prepared.columns):
        prepared = add_clinical_features(prepared)

    missing = [col for col in feature_columns if col not in prepared.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")
    return prepared[feature_columns]


def predict_sample_patients(
    models: dict[str, Any],
    preprocessor: Pipeline,
    patients_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Score sample patient profiles across every trained model."""
    raw_samples = build_sample_patients() if patients_df is None else patients_df
    sample_df = add_clinical_features(raw_samples)
    scaled = preprocessor.transform(sample_df[FEATURE_COLUMNS])

    rows: list[dict[str, Any]] = []
    for name, model in models.items():
        preds = model.predict(scaled)
        probs = (
            np.asarray(model.predict_proba(scaled)[:, 1], dtype=float)
            if hasattr(model, "predict_proba")
            else np.full(len(preds), np.nan)
        )
        for idx, profile in enumerate(sample_df["Profile"].tolist()):
            rows.append(
                {
                    "Model": name,
                    "Profile": profile,
                    "Predicted_Class": int(preds[idx]),
                    "Risk_Probability": float(round(probs[idx], 4)) if np.isfinite(probs[idx]) else float("nan"),
                    "Risk_Label": "High Risk" if int(preds[idx]) == 1 else "Low Risk",
                }
            )
    return pd.DataFrame(rows)


def predict_from_bundle(
    model_bundle_path: Path,
    input_csv: Path,
    output_csv: Path,
    sep: str = ";",
) -> pd.DataFrame:
    """Score raw or preprocessed patient records using a saved best_model.joblib bundle."""
    if not model_bundle_path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {model_bundle_path}")
    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    bundle = joblib.load(model_bundle_path)
    required_keys = {"model_name", "model", "preprocessor", "feature_columns"}
    if not required_keys.issubset(bundle):
        raise ValueError(f"Model bundle missing required keys: {sorted(required_keys)}")

    df = pd.read_csv(input_csv, sep=sep)
    if df.empty:
        raise ValueError(f"Input CSV '{input_csv}' is empty.")

    feature_columns: list[str] = list(bundle["feature_columns"])
    X_features = _prepare_inference_features(df, feature_columns)
    X_scaled = bundle["preprocessor"].transform(X_features)

    model = bundle["model"]
    preds = model.predict(X_scaled)
    has_proba = hasattr(model, "predict_proba")
    probs = (
        np.asarray(model.predict_proba(X_scaled)[:, 1], dtype=float)
        if has_proba
        else np.full(len(preds), np.nan)
    )

    scored = df.copy()
    scored["Risk_Probability"] = np.round(probs, 4)
    scored["Predicted_Class"] = np.asarray(preds, dtype=int)
    scored["Risk_Label"] = np.where(scored["Predicted_Class"] == 1, "High Risk", "Low Risk")
    sort_col = "Risk_Probability" if has_proba else "Predicted_Class"
    scored = scored.sort_values(sort_col, ascending=False).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_csv, index=False)
    LOGGER.info(
        "Scored %d patient records with %s -> %s",
        len(scored),
        bundle["model_name"],
        output_csv,
    )
    return scored


def run_pipeline(
    data_csv: Path = DEFAULT_DATA_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
    svm_max_train: int = 15000,
    drop_invalid_bp: bool = True,
    skip_plots: bool = False,
    no_show: bool = True,
) -> dict[str, Any]:
    """Run the complete cardiovascular disease modeling and reporting pipeline."""
    if cv_folds < 0 or cv_folds == 1:
        raise ValueError(f"cv_folds must be 0 or >= 2, got {cv_folds}")
    if svm_max_train < 0:
        raise ValueError(f"svm_max_train must be >= 0, got {svm_max_train}")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_dataset(data_csv)
    cleaned_df = preprocess_dataset(
        raw_df,
        drop_invalid_bp=drop_invalid_bp,
        drop_invalid_body_metrics=drop_invalid_bp,
    )

    if not skip_plots:
        generate_eda_plots(cleaned_df, output_dir, no_show=no_show)

    X_train_raw, _, X_train_scaled, X_test_scaled, y_train, y_test, preprocessor = split_and_scale(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
    )

    comparison_df, models, model_outputs, best_model_name = train_and_evaluate_models(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        random_state=random_state,
        svm_max_train=svm_max_train,
        X_train_raw=X_train_raw,
        cv_folds=cv_folds,
    )
    comparison_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    best_model = models[best_model_name]
    feature_imp_df = extract_feature_importance(
        best_model,
        FEATURE_COLUMNS,
        X_eval=X_test_scaled,
        y_eval=y_test,
        random_state=random_state,
    )
    feature_imp_path = output_dir / "feature_importance.csv"
    feature_imp_df.to_csv(feature_imp_path, index=False)

    if not skip_plots:
        generate_evaluation_plots(
            y_test, model_outputs, best_model_name, output_dir, no_show=no_show
        )
        generate_feature_importance_plot(
            feature_imp_df, best_model_name, output_dir, no_show=no_show
        )

    sample_preds = predict_sample_patients(models, preprocessor)
    sample_path = output_dir / "sample_predictions.csv"
    sample_preds.to_csv(sample_path, index=False)

    model_bundle_path = output_dir / "best_model.joblib"
    joblib.dump(
        {
            "model_name": best_model_name,
            "model": best_model,
            "preprocessor": preprocessor,
            "feature_columns": FEATURE_COLUMNS,
            "random_state": random_state,
        },
        model_bundle_path,
    )

    best_row = comparison_df.iloc[0].to_dict()
    metadata = {
        "rows_raw": len(raw_df),
        "rows_clean": len(cleaned_df),
        "features": FEATURE_COLUMNS,
        "test_size": test_size,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "svm_max_train": svm_max_train,
        "best_model_name": best_model_name,
        "selection_metric": "CV_AUC_Mean" if cv_folds >= 2 else "ROC_AUC",
        "best_model_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in best_row.items()
        },
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info("Model comparison:\n%s", comparison_df.to_string(index=False, float_format="%.4f"))
    LOGGER.info("Best model (%s): %s", metadata["selection_metric"], best_model_name)

    return {
        "rows_raw": len(raw_df),
        "rows_clean": len(cleaned_df),
        "comparison": comparison_df,
        "feature_importance": feature_imp_df,
        "best_model_name": best_model_name,
        "sample_predictions": sample_preds,
        "model_bundle_path": model_bundle_path,
        "metadata_path": metadata_path,
        "output_dir": output_dir,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Analyze cardiovascular data, compare 6 ML classifiers, or score new patient records."
    )
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV, help="Path to cardio_train.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for CSV and PNG outputs")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction held out for testing")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified K-Fold count for model selection (0 disables CV)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--svm-max-train",
        type=int,
        default=15000,
        help="Max training samples for SVM (0 uses the full training split)",
    )
    parser.add_argument(
        "--keep-invalid-bp",
        action="store_true",
        help="Skip filtering impossible blood pressure and height/weight outlier rows",
    )
    parser.add_argument("--predict-csv", type=Path, default=None, help="Score patient records CSV using a saved model bundle without retraining")
    parser.add_argument("--model-bundle", type=Path, default=DEFAULT_OUTPUT_DIR / "best_model.joblib", help="Saved model bundle path for --predict-csv")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_patients.csv", help="Output CSV path for --predict-csv")
    parser.add_argument("--sep", type=str, default=";", help="Delimiter for --predict-csv input file (default: ';')")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating PNG plots")
    parser.add_argument("--show", action="store_true", help="Display plot windows interactively")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    if args.predict_csv is not None:
        predict_from_bundle(
            model_bundle_path=args.model_bundle,
            input_csv=args.predict_csv,
            output_csv=args.output_csv,
            sep=args.sep,
        )
        return
    run_pipeline(
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
        svm_max_train=args.svm_max_train,
        drop_invalid_bp=not args.keep_invalid_bp,
        skip_plots=args.skip_plots,
        no_show=not args.show,
    )


if __name__ == "__main__":
    main()

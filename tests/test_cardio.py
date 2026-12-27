"""Offline unit and end-to-end smoke tests for cardio_trained_model.py."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import cardio_trained_model as ctm


def _make_synthetic_cardio_df(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    risk = np.array([0] * (n_rows // 2) + [1] * (n_rows - n_rows // 2))
    df = pd.DataFrame(
        {
            "id": np.arange(n_rows),
            "age": (16000 + risk * 4500 + rng.integers(-800, 800, size=n_rows)),
            "gender": rng.integers(1, 3, size=n_rows),
            "height": rng.integers(155, 190, size=n_rows),
            "weight": (62.0 + risk * 24.0 + rng.normal(0, 4.0, size=n_rows)).round(1),
            "ap_hi": 112 + risk * 38 + rng.integers(-5, 6, size=n_rows),
            "ap_lo": 74 + risk * 22 + rng.integers(-4, 5, size=n_rows),
            "cholesterol": np.where(risk == 1, rng.integers(2, 4, size=n_rows), 1),
            "gluc": rng.integers(1, 3, size=n_rows),
            "smoke": rng.integers(0, 2, size=n_rows),
            "alco": rng.integers(0, 2, size=n_rows),
            "active": np.where(risk == 1, 0, 1),
            "cardio": risk,
        }
    )
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def test_load_dataset_validates_missing_file_columns_and_target(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ctm.load_dataset(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"age": [18000], "cardio": [0]}).to_csv(bad_csv, sep=";", index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        ctm.load_dataset(bad_csv)

    bad_target_csv = tmp_path / "bad_target.csv"
    bad_df = _make_synthetic_cardio_df(10)
    bad_df.loc[0, "cardio"] = 2
    bad_df.to_csv(bad_target_csv, sep=";", index=False)
    with pytest.raises(ValueError, match="binary target"):
        ctm.load_dataset(bad_target_csv)


def test_preprocess_derives_clinical_features_and_filters_outliers() -> None:
    df = _make_synthetic_cardio_df(20)
    # Inject invalid BP rows, an impossible height row, one duplicate, and one same-year patient.
    df.loc[0, "ap_hi"] = -120
    df.loc[1, "ap_hi"] = 90
    df.loc[1, "ap_lo"] = 140
    df.loc[4, "height"] = 55
    dup = df.iloc[2].copy()
    dup["id"] = 999
    same_year_patient = df.iloc[3].copy()
    same_year_patient["id"] = 1000
    same_year_patient["age"] = int(same_year_patient["age"]) + 5
    df = pd.concat([df, pd.DataFrame([dup, same_year_patient])], ignore_index=True)

    cleaned = ctm.preprocess_dataset(
        df,
        drop_invalid_bp=True,
        drop_duplicates=True,
        drop_invalid_body_metrics=True,
    )

    assert list(cleaned.columns) == [*ctm.FEATURE_COLUMNS, ctm.TARGET_COL]
    assert "bmi" in cleaned.columns
    assert "pulse_pressure" in cleaned.columns
    assert (cleaned["systolic"] >= cleaned["diastolic"]).all()
    assert (cleaned["height"] >= 100).all()
    assert len(cleaned) == 18


def test_split_and_scale_imputes_nans_and_prevents_leakage() -> None:
    cleaned = ctm.preprocess_dataset(_make_synthetic_cardio_df(80))
    cleaned.loc[0, "weight"] = np.nan
    X_train, X_test, X_tr_s, X_te_s, y_train, y_test, preprocessor = ctm.split_and_scale(
        cleaned, test_size=0.25, random_state=42
    )

    assert len(X_train) == 60
    assert len(X_test) == 20
    assert not np.isnan(X_tr_s).any()
    assert not np.isnan(X_te_s).any()
    assert y_train.value_counts().to_dict() == {0: 30, 1: 30}
    assert y_test.value_counts().to_dict() == {0: 10, 1: 10}
    scaler = preprocessor.named_steps["standardscaler"]
    imputer = preprocessor.named_steps["simpleimputer"]
    assert np.allclose(scaler.mean_, imputer.transform(X_train).mean(axis=0))


def test_train_and_evaluate_rejects_negative_svm_cap() -> None:
    X = np.zeros((10, len(ctm.FEATURE_COLUMNS)))
    y = pd.Series([0] * 5 + [1] * 5)
    with pytest.raises(ValueError, match="svm_max_train"):
        ctm.train_and_evaluate_models(X, X, y, y, svm_max_train=-1)


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "cardio_train.csv"
    output_dir = tmp_path / "outputs"
    _make_synthetic_cardio_df(80).to_csv(csv_path, sep=";", index=False)

    result = ctm.run_pipeline(
        data_csv=csv_path,
        output_dir=output_dir,
        test_size=0.25,
        random_state=42,
        svm_max_train=0,
        no_show=True,
    )

    assert result["rows_raw"] == 80
    assert result["rows_clean"] == 80
    assert len(result["comparison"]) == 5
    assert result["best_model_name"] in set(result["comparison"]["Model"])
    assert len(result["sample_predictions"]) == 10

    for filename in (
        "eda_overview.png",
        "correlation_matrix.png",
        "roc_curves.png",
        "best_model_confusion_matrix.png",
        "model_comparison.csv",
        "sample_predictions.csv",
        "best_model.joblib",
        "run_metadata.json",
    ):
        path = output_dir / filename
        assert path.is_file(), f"Missing {filename}"
        assert path.stat().st_size > 0

    bundle = joblib.load(output_dir / "best_model.joblib")
    assert bundle["model_name"] == result["best_model_name"]
    assert bundle["feature_columns"] == ctm.FEATURE_COLUMNS

    metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model_name"] == result["best_model_name"]
    assert metadata["features"] == ctm.FEATURE_COLUMNS


def test_run_pipeline_skip_plots(tmp_path: Path) -> None:
    csv_path = tmp_path / "cardio_train.csv"
    output_dir = tmp_path / "outputs_no_plots"
    _make_synthetic_cardio_df(60).to_csv(csv_path, sep=";", index=False)

    ctm.run_pipeline(data_csv=csv_path, output_dir=output_dir, svm_max_train=0, skip_plots=True)
    assert (output_dir / "best_model.joblib").is_file()
    assert not (output_dir / "roc_curves.png").exists()

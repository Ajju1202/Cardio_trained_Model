"""Offline unit and end-to-end smoke tests for cardio_trained_model.py."""

from __future__ import annotations

from pathlib import Path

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


def test_load_dataset_validates_missing_file_and_columns(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ctm.load_dataset(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"age": [18000], "cardio": [0]}).to_csv(bad_csv, sep=";", index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        ctm.load_dataset(bad_csv)


def test_preprocess_renames_ap_lo_and_filters_invalid_bp() -> None:
    df = _make_synthetic_cardio_df(20)
    # Inject invalid blood pressure rows and one duplicate
    df.loc[0, "ap_hi"] = -120
    df.loc[1, "ap_hi"] = 90
    df.loc[1, "ap_lo"] = 140
    dup = df.iloc[2].copy()
    dup["id"] = 999
    same_year_patient = df.iloc[3].copy()
    same_year_patient["id"] = 1000
    same_year_patient["age"] = int(same_year_patient["age"]) + 5
    df = pd.concat([df, pd.DataFrame([dup, same_year_patient])], ignore_index=True)

    cleaned = ctm.preprocess_dataset(df, drop_invalid_bp=True, drop_duplicates=True)

    assert list(cleaned.columns) == [*ctm.FEATURE_COLUMNS, ctm.TARGET_COL]
    assert "ap_low" not in cleaned.columns
    assert "ap_lo" not in cleaned.columns
    assert "id" not in cleaned.columns
    assert "age" not in cleaned.columns
    assert (cleaned["systolic"] >= cleaned["diastolic"]).all()
    assert len(cleaned) == 19


def test_split_and_scale_prevents_leakage() -> None:
    cleaned = ctm.preprocess_dataset(_make_synthetic_cardio_df(80))
    X_train, X_test, X_tr_s, X_te_s, y_train, y_test, scaler = ctm.split_and_scale(
        cleaned, test_size=0.25, random_state=42
    )

    assert len(X_train) == 60
    assert len(X_test) == 20
    assert X_tr_s.shape == (60, len(ctm.FEATURE_COLUMNS))
    assert X_te_s.shape == (20, len(ctm.FEATURE_COLUMNS))
    assert y_train.value_counts().to_dict() == {0: 30, 1: 30}
    assert y_test.value_counts().to_dict() == {0: 10, 1: 10}
    assert np.allclose(scaler.mean_, X_train.mean().to_numpy())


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
        "model_comparison.csv",
        "sample_predictions.csv",
    ):
        path = output_dir / filename
        assert path.is_file(), f"Missing {filename}"
        assert path.stat().st_size > 0

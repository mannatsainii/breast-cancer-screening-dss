"""Tests for the screening module and the cross-validation helper."""
import numpy as np
import pandas as pd
import pytest

from src.data import load_data
from src.model import build_models, cross_validate_models, train_models
from src.screening import check_measurements, screen, validate_features


@pytest.fixture(scope="module")
def trained():
    X_train, X_test, y_train, y_test, features = load_data()
    models = train_models(build_models(), X_train, y_train)
    return models, X_test, y_test, features


def test_screen_returns_one_row_per_patient(trained):
    models, X_test, _, _ = trained
    report = screen(models["SVM"], X_test[:5])
    assert len(report) == 5
    assert list(report.columns) == ["Prediction", "Confidence", "Rule", "Risk", "Recommendation"]
    assert report["Confidence"].between(0, 1).all()


def test_screen_patient_zero_is_urgent(trained):
    models, X_test, _, _ = trained
    row = screen(models["SVM"], X_test[0].reshape(1, -1)).iloc[0]
    assert (row["Prediction"], row["Rule"], row["Risk"]) == ("Malignant", "R2", "URGENT")


def test_screen_unsure_patient_is_inconclusive(trained):
    models, X_test, _, _ = trained
    row = screen(models["SVM"], X_test[3].reshape(1, -1)).iloc[0]
    assert (row["Rule"], row["Risk"]) == ("R1", "INCONCLUSIVE")


def test_validate_accepts_correct_table(trained):
    _, X_test, _, features = trained
    table = validate_features(pd.DataFrame(X_test[:3], columns=features), features)
    assert table.shape == (3, 30)


def test_validate_rejects_missing_columns(trained):
    _, X_test, _, features = trained
    with pytest.raises(ValueError, match="Missing"):
        validate_features(pd.DataFrame(X_test[:3], columns=features).iloc[:, :10], features)


def test_validate_rejects_non_numbers_and_empty(trained):
    _, X_test, _, features = trained
    bad = pd.DataFrame(X_test[:3], columns=features).astype(object)
    bad.iloc[0, 0] = "abc"
    with pytest.raises(ValueError, match="not numbers"):
        validate_features(bad, features)
    with pytest.raises(ValueError, match="no patient"):
        validate_features(pd.DataFrame(columns=features), features)


def test_cross_validation_reports_sensible_scores():
    X_train, X_test, y_train, y_test, _ = load_data()
    summary = cross_validate_models(
        build_models(), np.vstack([X_train, X_test]), np.concatenate([y_train, y_test])
    )
    assert set(summary) == {"Decision Tree", "KNN (k=5)", "SVM"}
    assert all(0.85 < v["CV Accuracy"] <= 1.0 for v in summary.values())


def test_check_measurements_accepts_good_values(trained):
    _, X_test, _, _ = trained
    assert check_measurements(X_test[0]) is None


def test_check_measurements_rejects_empty_and_negative(trained):
    _, X_test, _, _ = trained
    empty = X_test[0].copy()
    empty[5] = np.nan
    negative = X_test[0].copy()
    negative[2] = -1.0
    assert "empty or not numbers" in check_measurements(empty)
    assert "negative" in check_measurements(negative)

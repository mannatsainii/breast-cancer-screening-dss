"""Screening module: runs a trained model on patients and applies the expert rules.

Used by both the command-line program (main.py) and the web app (app.py), so the
logic is written once and shared.
"""
import numpy as np
import pandas as pd

from src.advisor import recommend
from src.data import CLASS_NAMES


def screen(model, X):
    """Predict one or more patients and attach the expert system's advice.

    X -- a 2D array-like, one row per patient and 30 columns.
    Returns a DataFrame with Prediction, Confidence, Rule, Risk and Recommendation.
    """
    X = np.asarray(X, dtype=float)
    probabilities = model.predict_proba(X)
    rows = []
    for p in probabilities:
        best = int(p.argmax())
        label = CLASS_NAMES[int(model.classes_[best])]
        confidence = float(p[best])
        rule, risk, advice = recommend(label, confidence)
        rows.append({
            "Prediction": label,
            "Confidence": confidence,
            "Rule": rule,
            "Risk": risk,
            "Recommendation": advice,
        })
    return pd.DataFrame(rows)


def validate_features(df, feature_names):
    """Check an uploaded table has exactly the 30 expected numeric columns.

    Returns the table with columns in the right order, or raises ValueError with
    a plain-English message explaining what is wrong.
    """
    missing = [name for name in feature_names if name not in df.columns]
    if missing:
        examples = ", ".join(str(name) for name in missing[:3])
        raise ValueError(f"Missing {len(missing)} required column(s), for example: {examples}")
    table = df[feature_names].apply(pd.to_numeric, errors="coerce")
    if table.isna().any().any():
        raise ValueError("Some values are empty or not numbers. Please fix them and upload again.")
    if len(table) == 0:
        raise ValueError("The file has no patient rows.")
    return table


def check_measurements(values):
    """Check the 30 typed-in measurements. Returns an error message, or None if all is fine."""
    array = np.asarray(values, dtype=float)
    if np.isnan(array).any():
        return "One or more measurements are empty or not numbers. Please type a number in every row."
    if (array < 0).any():
        return "Measurements cannot be negative. Please correct the value and try again."
    return None

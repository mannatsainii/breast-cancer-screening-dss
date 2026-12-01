"""Breast Cancer Screening Decision Support System (AI Lab mini project).

Command-line version.  (For the web interface run:  streamlit run app.py)

Run:  python main.py              -> trains, compares models, shows demo patients
      python main.py --patient 7  -> shows the advice for test patient number 7
"""
import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import export_text

from src.data import CLASS_NAMES, load_data
from src.model import build_models, cross_validate_models, evaluate, pick_best, train_models
from src.screening import screen

RESULTS_DIR = Path("results")

# Newer scikit-learn versions print a harmless notice about SVC; hide it for a clean output
warnings.filterwarnings("ignore", category=FutureWarning)


def analyse_patient(model, X_test, y_test, index):
    """Predict one test patient and print the system's advice."""
    row = screen(model, X_test[index].reshape(1, -1)).iloc[0]
    actual = CLASS_NAMES[int(y_test[index])]
    print(f"\nPatient #{index}")
    print(f"  Model prediction : {row['Prediction']} (confidence {row['Confidence']:.0%})")
    print(f"  Rule fired       : {row['Rule']}")
    print(f"  Risk level       : {row['Risk']}")
    print(f"  Recommendation   : {row['Recommendation']}")
    print(f"  (Actual result in dataset: {actual})")


def main():
    parser = argparse.ArgumentParser(description="Breast Cancer Screening DSS")
    parser.add_argument("--patient", type=int, help="test patient number to analyse")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test, feature_names = load_data()
    print(f"Training patients: {len(X_train)} | Testing patients: {len(X_test)}")

    models = train_models(build_models(), X_train, y_train)
    results = {name: evaluate(model, X_test, y_test) for name, model in models.items()}

    table = pd.DataFrame(results).T.round(3)
    print("\nModel comparison (positive class = Malignant):")
    print(table.to_string())
    table.to_csv(RESULTS_DIR / "model_comparison.csv")

    # 5-fold cross-validation on all 569 patients for a fairer comparison
    X_all, y_all = np.vstack([X_train, X_test]), np.concatenate([y_train, y_test])
    cv_table = pd.DataFrame(cross_validate_models(build_models(), X_all, y_all)).T.round(3)
    print("\n5-fold cross-validation (all 569 patients):")
    print(cv_table.to_string())
    cv_table.to_csv(RESULTS_DIR / "cross_validation.csv")

    best_name = pick_best(results)
    best_model = models[best_name]
    print(f"\nBest model for screening (fewest missed cancers): {best_name}")

    # Save a confusion matrix picture for the best model
    ConfusionMatrixDisplay.from_estimator(
        best_model, X_test, y_test,
        display_labels=[CLASS_NAMES[0], CLASS_NAMES[1]],
    )
    plt.title(f"Confusion matrix - {best_name}")
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save the rules the decision tree learned (easy to read and explain)
    rules = export_text(models["Decision Tree"], feature_names=feature_names)
    (RESULTS_DIR / "decision_tree_rules.txt").write_text(rules)

    if args.patient is not None:
        if not 0 <= args.patient < len(X_test):
            parser.error(f"--patient must be between 0 and {len(X_test) - 1}")
        analyse_patient(best_model, X_test, y_test, args.patient)
    else:
        print("\n--- Demo: advice for 5 sample patients ---")
        for index in range(5):
            analyse_patient(best_model, X_test, y_test, index)

    print("\nSaved files are in the 'results' folder.")


if __name__ == "__main__":
    main()

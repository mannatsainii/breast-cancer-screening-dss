"""Tests for the data and model modules."""
from src.data import load_data
from src.model import build_models, evaluate, pick_best, train_models


def test_data_split_sizes():
    X_train, X_test, y_train, y_test, features = load_data()
    assert len(X_train) + len(X_test) == 569
    assert len(X_test) == 114
    assert len(features) == 30


def test_models_reach_good_accuracy():
    X_train, X_test, y_train, y_test, _ = load_data()
    models = train_models(build_models(), X_train, y_train)
    for name, model in models.items():
        assert evaluate(model, X_test, y_test)["Accuracy"] > 0.90, name


def test_pick_best_prefers_higher_recall():
    results = {
        "A": {"Recall": 0.90, "Accuracy": 0.99},
        "B": {"Recall": 0.95, "Accuracy": 0.90},
    }
    assert pick_best(results) == "B"

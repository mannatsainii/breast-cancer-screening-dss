"""Model module: trains three machine learning models and measures how good they are."""
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MALIGNANT = 0  # label of the "cancer" class in this dataset


def build_models(seed=42):
    """Create the three models. KNN and SVM need scaled numbers, so they get a scaler."""
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
    }


def train_models(models, X_train, y_train):
    """Teach every model using the training data."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def evaluate(model, X_test, y_test):
    """Return accuracy, precision, recall and F1. 'Positive' means cancer (Malignant)."""
    predictions = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, pos_label=MALIGNANT),
        "Recall": recall_score(y_test, predictions, pos_label=MALIGNANT),
        "F1": f1_score(y_test, predictions, pos_label=MALIGNANT),
    }


def pick_best(results):
    """Choose the model that misses the fewest cancers (highest recall).

    If two models tie on recall, the one with higher accuracy wins.
    """
    return max(results, key=lambda name: (results[name]["Recall"], results[name]["Accuracy"]))


def cross_validate_models(models, X, y, folds=5, seed=42):
    """Check each model more fairly by testing it on 5 different splits of the data.

    A single train/test split can be lucky or unlucky. Cross-validation repeats the
    test several times and averages the result. Returns mean and spread (std).
    """
    scoring = {
        "accuracy": "accuracy",
        "recall": make_scorer(recall_score, pos_label=MALIGNANT),
    }
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    summary = {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=splitter, scoring=scoring)
        summary[name] = {
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Accuracy Std": scores["test_accuracy"].std(),
            "CV Recall": scores["test_recall"].mean(),
            "CV Recall Std": scores["test_recall"].std(),
        }
    return summary

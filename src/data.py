"""Data module: loads the dataset and splits it into training and testing parts.

The dataset is built into scikit-learn (Breast Cancer Wisconsin, 569 patients,
30 tumour measurements each), so nothing needs to be downloaded.

Note: in this dataset the label 0 = Malignant (cancer) and 1 = Benign (not cancer).
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

CLASS_NAMES = {0: "Malignant", 1: "Benign"}


def load_data(test_size=0.2, seed=42):
    """Return X_train, X_test, y_train, y_test and the list of feature names."""
    dataset = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=test_size,
        random_state=seed,        # fixed seed -> same split every run (reproducible)
        stratify=dataset.target,  # keep the same cancer/non-cancer ratio in both parts
    )
    feature_names = [str(name) for name in dataset.feature_names]  # plain text names
    return X_train, X_test, y_train, y_test, feature_names

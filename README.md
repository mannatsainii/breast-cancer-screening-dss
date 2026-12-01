# Breast Cancer Screening Decision Support System

### AI Lab Mini Project | Course Code: 18B1WCI772

**Developed by:** Mannat Saini  
**Department:** Computer Science and Engineering

---

## Overview

The Breast Cancer Screening Decision Support System is a machine learning-based application designed to classify breast tumour samples as **Malignant** or **Benign** based on diagnostic measurements.

The system uses three classification algorithms — Decision Tree, K-Nearest Neighbours (KNN), and Support Vector Machine (SVM) — and compares their performance using standard evaluation metrics. The best-performing model is integrated into a decision support system that combines machine learning predictions with a rule-based expert system to generate risk categories and recommendations.

The project also provides an interactive interface for individual screening, batch prediction, and model performance comparison.

## Objectives

- Develop a machine learning system for breast tumour classification.
- Compare multiple classification algorithms.
- Evaluate models using accuracy, precision, recall, F1-score, and cross-validation.
- Implement a rule-based expert system for interpreting predictions.
- Develop an interactive interface for screening and analysis.

## Dataset

The project uses the **Wisconsin Diagnostic Breast Cancer (WDBC) dataset**, available through Scikit-learn.

| Dataset characteristic | Description |
|---|---|
| Total samples | 569 |
| Total features | 30 |
| Malignant samples | 212 |
| Benign samples | 357 |
| Training set | 455 samples |
| Testing set | 114 samples |
| Data split | 80:20 |
| Stratification | Applied |
| Random state | 42 |

The dataset contains numerical measurements extracted from breast tumour cell nuclei, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

Each measurement is represented through mean, standard error, and worst-value statistics.

## Methodology

The system follows the following workflow:

1. Dataset loading and preprocessing.
2. Stratified train-test splitting.
3. Model training using three classification algorithms.
4. Model evaluation and comparison.
5. Selection of the best-performing classifier.
6. Prediction of tumour classification.
7. Application of rule-based decision logic.
8. Generation of risk assessment and recommendations.

### Machine Learning Models

The following algorithms were implemented:

- **Decision Tree Classifier** – classifies samples using feature-based decision rules.
- **K-Nearest Neighbours (KNN)** – predicts the class based on neighbouring samples.
- **Support Vector Machine (SVM)** – identifies an optimal decision boundary between classes.

Feature scaling was applied to KNN and SVM using StandardScaler.

## Model Evaluation

The models were evaluated using accuracy, precision, recall, F1-score, and five-fold cross-validation.

### Test Set Performance

| Model | Accuracy | Precision |

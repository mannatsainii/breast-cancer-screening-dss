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

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 93.9% | 90.7% | 92.9% | 91.8% |
| KNN | 95.6% | 95.1% | 92.9% | 94.0% |
| SVM | **98.2%** | **97.6%** | **97.6%** | **97.6%** |

### Cross-Validation Performance

| Model | Mean Accuracy | Mean Recall |
|---|---:|---:|
| Decision Tree | 91.6% | 89.6% |
| KNN | 96.5% | 92.5% |
| SVM | **97.9%** | **96.2%** |

Based on the evaluation results, SVM was selected as the primary model for the decision support system.

## Rule-Based Expert System

A rule-based expert system was implemented to interpret the model's predicted class and confidence score.

The system applies five IF–THEN rules to generate a risk category and corresponding recommendation:

| Rule | Condition | Output |
|---|---|---|
| R1 | Confidence below 70% | Inconclusive |
| R2 | Malignant prediction with confidence ≥ 90% | Urgent |
| R3 | Malignant prediction with confidence between 70% and 90% | High |
| R4 | Benign prediction with confidence ≥ 90% | Low |
| R5 | Benign prediction with confidence between 70% and 90% | Moderate |

The recommendations are intended to demonstrate the integration of machine learning with rule-based decision support. They are not medical guidelines.

## Application Features

- Individual patient screening
- Adjustable tumour measurements
- Batch prediction using CSV files
- Comparison of Decision Tree, KNN, and SVM
- Model performance metrics
- Confusion matrices and cross-validation results
- Rule-based risk classification
- Downloadable prediction results
- Interactive Streamlit interface

## Technologies Used

- Python
- Scikit-learn
- NumPy
- Pandas
- Streamlit
- Matplotlib
- Pytest

## Project Structure

```text
breast-cancer-screening-dss/
│
├── app.py
├── main.py
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── advisor.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   └── screening.py
│
├── tests/
│   ├── test_advisor.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_screening.py
│
├── docs/
│   ├── 01_SRS.md
│   ├── 02_Design.md
│   ├── 03_Testing.md
│   └── images/
│
├── results/
│   ├── confusion_matrix.png
│   ├── cross_validation.csv
│   ├── decision_tree_rules.txt
│   └── model_comparison.csv
│
└── .streamlit/
```

## Running the Application

### Web Application

Install the required Python libraries and run:

```bash
streamlit run app.py
```

The application opens in a web browser and provides access to the screening, batch prediction, model comparison, and system overview sections.

### Command-Line Interface

Run the command-line implementation using:

```bash
python main.py
```

To screen an individual test sample:

```bash
python main.py --patient 7
```

### Testing

The automated test suite can be executed using:

```bash
python -m pytest
```

## Limitations

- The system uses a publicly available dataset and is intended for academic demonstration.
- The dataset may not represent the diversity of real-world clinical populations.
- Model predictions depend on the quality and characteristics of the input data.
- The rule-based recommendations use predefined thresholds and have not been clinically validated.
- The application is not intended to replace medical diagnosis or professional clinical judgement.

## Future Scope

- Evaluation using larger and more diverse datasets.
- Integration with additional diagnostic features and datasets.
- Improved explainability of machine learning predictions.
- Development of a more comprehensive decision support interface.
- Clinical validation and evaluation before any real-world medical application.



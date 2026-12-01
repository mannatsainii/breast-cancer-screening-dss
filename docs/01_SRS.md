# Software Requirements Specification (SRS)

## 1. Introduction
**Purpose:** Define what the Breast Cancer Screening Decision Support System must do.
**Scope:** A Python program that classifies a tumour as Malignant or Benign from 30 measurements and
recommends a follow-up action. It is for academic use and is not a medical device.
**Intended users:** Students and evaluators (demonstration); in a real setting, a clinician reviewing screening results.

## 2. Overall description
- **Environment:** Python 3.9+, runs from the command line on Windows, Mac or Linux.
- **Data:** Wisconsin Diagnostic Breast Cancer dataset (569 patients, 30 numeric features, 212 malignant and
  357 benign), bundled with scikit-learn. No download or account is needed.
- **Assumptions:** Input measurements are already available and valid. The dataset is a fair sample for demonstration.
- **Constraints:** Must run on an ordinary laptop in under a few seconds, using only free libraries.

## 3. Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | The system shall load the dataset and split it into 80% training and 20% testing data. |
| FR-2 | The system shall train three models: Decision Tree, KNN and SVM. |
| FR-3 | The system shall report accuracy, precision, recall and F1 for each model. |
| FR-4 | The system shall select the model with the highest recall for the Malignant class. |
| FR-5 | The system shall predict a class and a confidence score for a patient. |
| FR-6 | The system shall apply rules R1 to R5 to give a risk level and a recommendation. |
| FR-7 | The system shall state which rule produced each recommendation. |
| FR-8 | The system shall save a results table, a confusion matrix image and the decision tree rules. |
| FR-9 | The user shall be able to analyse a chosen test patient with `--patient N`. |
| FR-10 | The system shall provide a web interface with sections for single-patient screening, batch screening, model comparison and an explanation of how it works. |
| FR-11 | The user shall be able to start from a sample patient or the average patient, edit any of the 30 measurements, with the result updating instantly. |
| FR-12 | The user shall be able to upload a CSV of patients, view a result for each, and download the results as CSV. |
| FR-13 | The system shall check inputs (missing columns, non-numeric or negative values, empty file) and show a clear error message. |
| FR-14 | The system shall estimate each model with 5-fold cross-validation in addition to the single train/test split. |
| FR-15 | The user shall be able to choose which model is used for screening (default: the best model). |

## 4. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Reproducibility:** results are identical on every run (fixed random seed). |
| NFR-2 | **Explainability:** every recommendation names its rule; the tree rules are exported as readable text. |
| NFR-3 | **Usability:** one command runs the whole system; output is plain English. |
| NFR-4 | **Maintainability:** separate modules for data, models and rules; each function has a docstring. |
| NFR-5 | **Performance:** full run completes in under 10 seconds. |
| NFR-6 | **Honesty:** the interface footer and the report shall state that the system is built on a public dataset and is not clinically validated. |
| NFR-7 | **Usability:** the web interface shall need no technical knowledge; the header stays fixed while the page scrolls, risk levels are colour-coded and results are shown in plain words. |

## 5. Expert system rules (checked top to bottom, first match wins)

| Rule | Condition | Risk level | Advice |
|---|---|---|---|
| R1 | confidence < 70% | INCONCLUSIVE | Repeat the test and consult a doctor |
| R2 | Malignant and confidence >= 90% | URGENT | Refer to a specialist immediately |
| R3 | Malignant | HIGH | Schedule further tests (biopsy) soon |
| R4 | Benign and confidence >= 90% | LOW | Continue routine yearly screening |
| R5 | Benign | MODERATE | Follow-up check in 3 to 6 months |

## 6. Use cases

**UC-1 Screen one patient (web).** Trigger: user opens `streamlit run app.py`.
Steps: user picks a sample patient and optionally edits measurements. The system predicts, applies the
rules and shows a colour-coded risk box, prediction, confidence, rule fired and probability chart.
Error case: a blank, non-numeric or negative value produces a clear error message.

**UC-2 Screen many patients (web).** Trigger: user uploads a CSV with the 30 columns.
Steps: system validates the file, screens every patient, shows a results table and a risk summary chart, and
offers the results as a CSV download. Error case: wrong or missing columns produce a clear message.

**UC-3 Compare models (web).** User opens the Model comparison section and sees the metrics table,
cross-validation table and confusion matrices.

**UC-4 Analyse a patient (command line).** Trigger: `python main.py --patient 7`.
Result: prediction, confidence, rule fired, risk level and recommendation are printed.
Error case: a patient number outside 0 to 113 produces a clear error message.

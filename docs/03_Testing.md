# Testing Document

## 1. Strategy
- **Unit tests (automated, pytest):** check each rule and each module on its own.
- **Interface test (automated and manual):** the web app was loaded and driven in a real browser (every section, a sample upload, a wrong upload, the fixed header while scrolling) with no errors; a manual walkthrough is listed below.
- **System test (manual):** run `python main.py` and confirm the output and the files in `results/`.

Run all automated tests with `python -m pytest`. Current status: **22 tests, all passing.**

## 2. Unit test cases

| ID | Test | Input | Expected | Maps to |
|---|---|---|---|---|
| T1 | Low confidence is inconclusive | Benign 0.56; Malignant 0.60 | R1, INCONCLUSIVE | FR-6 |
| T2 | Sure malignant is urgent | Malignant 0.95 | R2, URGENT | FR-6 |
| T3 | Probably malignant is high | Malignant 0.80 | R3, HIGH | FR-6 |
| T4 | Sure benign is low | Benign 0.97 | R4, LOW | FR-6 |
| T5 | Probably benign is moderate | Benign 0.75 | R5, MODERATE | FR-6 |
| T6 | Boundary values | Malignant 0.90; Benign 0.70; Benign 0.699 | R2; R5; R1 | FR-6 |
| T7 | Invalid input rejected | confidence 1.5; label "Unknown" | ValueError | NFR |
| T8 | Data split sizes | default split | 455 train, 114 test, 30 features | FR-1 |
| T9 | Models reach good accuracy | all 3 models | accuracy above 90% | FR-2, FR-3 |
| T10 | Best model uses recall | recall 0.90 vs 0.95 | model with 0.95 chosen | FR-4 |
| T11 | Screening output shape | 5 patients | 5 rows, 5 columns, confidence between 0 and 1 | FR-5 |
| T12 | Patient 0 is urgent | test patient 0 | Malignant, R2, URGENT | FR-5, FR-6 |
| T13 | Unsure patient is inconclusive | test patient 3 | R1, INCONCLUSIVE | FR-6 |
| T14 | Valid upload accepted | table with the 30 columns | accepted, 3 rows by 30 columns | FR-12 |
| T15 | Missing columns rejected | table with only 10 columns | ValueError "Missing" | FR-13 |
| T16 | Bad values and empty file rejected | text in a number column; no rows | ValueError | FR-13 |
| T17 | Cross-validation sensible | all 569 patients, 5 folds | 3 models, each accuracy above 85% | FR-14 |
| T18 | Typed values accepted | a real patient's 30 values | no error message | FR-13 |
| T19 | Empty or negative values rejected | one empty value; one value of -1 | message mentioning "empty or not numbers"; message mentioning "negative" | FR-13 |
| T20 | Every feature has a description | the 30 feature names | each has a description of more than 15 characters | FR-11 |
| T21 | Description wording | "mean radius", "radius error", "worst area" | start with Average, Variation, Largest | FR-11 |
| T22 | Unknown feature rejected | "shoe size" | ValueError | FR-13 |

## 3. System test cases (manual)

| ID | Action | Expected result | Result |
|---|---|---|---|
| S1 | `python main.py` | Comparison table, best model name and 5 patient reports printed | Pass |
| S2 | Check `results/` folder | `model_comparison.csv`, `confusion_matrix.png`, `decision_tree_rules.txt` exist | Pass |
| S3 | `python main.py --patient 7` | One patient report printed | Pass |
| S4 | `python main.py --patient 500` | Clear error: number must be between 0 and 113 | Pass |
| S5 | Run twice | Identical results both times | Pass |
| S6 | `streamlit run app.py` | Browser opens with the fixed header and four sections, no errors | Pass |
| S7 | Select Test patient #3 | Blue INCONCLUSIVE box, 56% confidence, rule R1 | Pass |
| S8 | Clear a value or type a negative number in a measurement table | Red error message; no result is shown until it is fixed | [ ] tick after trying |
| S9 | Download sample CSV, upload it | Risk counts and results table appear; results can be downloaded | Pass |
| S10 | Upload a CSV with missing columns | Clear error message, no crash | Pass |
| S11 | Switch model in the sidebar | Results update for the chosen model | Pass |

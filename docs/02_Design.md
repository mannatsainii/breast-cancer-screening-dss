# Design Document

## 1. Architecture
A simple pipeline with four modules and two entry points (a web app and a command-line program).

```mermaid
flowchart LR
    A[data.py<br/>load and split] --> B[model.py<br/>train, evaluate,<br/>cross-validate 3 models]
    B --> C[Best model<br/>highest recall]
    C --> S[screening.py<br/>predict + confidence]
    S --> D[advisor.py<br/>rules R1 to R5]
    D --> E[Risk level + advice]
    B --> F[results folder<br/>tables, plot, tree rules]
    W[app.py<br/>web interface] -. uses .-> S
    G[main.py<br/>command line] -. uses .-> S
```

## 2. Modules

| Module | Responsibility | Key functions |
|---|---|---|
| `src/data.py` | Load the dataset, split 80/20 with a fixed seed | `load_data()` |
| `src/model.py` | Build, train, evaluate and cross-validate the models, choose the best | `build_models()`, `train_models()`, `evaluate()`, `cross_validate_models()`, `pick_best()` |
| `src/features.py` | Plain-English meaning of each of the 30 measurements | `describe_feature()` |
| `src/screening.py` | Run a model on one or many patients, attach the advice, validate uploaded tables and typed values | `screen()`, `validate_features()`, `check_measurements()` |
| `src/advisor.py` | Convert prediction and confidence into advice using rules | `recommend()` |
| `app.py` | Web interface with four sections (Streamlit) | `get_system()`, `show_risk()` |
| `main.py` | Command-line interface and reporting | `main()`, `analyse_patient()` |

## 3. Design decisions and reasons

| Decision | Reason |
|---|---|
| Use the built-in scikit-learn dataset | No downloads, works offline, same data for everyone |
| Pick the model by **recall**, not accuracy | In screening, missing a cancer is worse than a false alarm |
| Scale data for KNN and SVM using a pipeline | They compare distances, so large numbers would otherwise dominate; the pipeline also avoids test-data leakage |
| Keep the Decision Tree small (`max_depth=4`) | Prevents memorising the data and keeps its rules readable |
| Rule-based advisor kept separate from the model | Rules can be changed by a domain expert without retraining anything |
| Fixed random seed | Results are reproducible |
| Web interface built with Streamlit | A non-technical user can operate it in a browser with no code; the same logic is reused by the command line |
| 5-fold cross-validation | One train/test split can be lucky or unlucky; averaging five splits is a fairer comparison |
| Models are trained once and cached in the web app | The page stays fast when the user clicks around |
| Validate every uploaded file | Bad input gives a clear message instead of a crash |

## 4. Software engineering principles applied

- **Modularity and separation of concerns:** data, models, rules and interface are separate files.
- **Single responsibility:** each function does one job.
- **Don't repeat yourself (DRY):** the screening logic is written once in `screening.py` and reused by both interfaces.
- **Readability:** meaningful names, docstrings and comments on every function and rule.
- **Input validation:** the advisor rejects invalid labels or confidence values.
- **Testability:** the rules are plain functions, so each can be tested alone (see `docs/03_Testing.md`).
- **Reproducibility:** fixed seed and a pinned dataset.
- **Version control:** all work is tracked with Git and hosted on GitHub.
- **Documentation:** SRS, design, testing, report and README live in the repository.

## 5. Data flow (one patient)
1. 30 measurements enter the chosen model (typed in the web app, uploaded as CSV, or taken from the test set).
2. The model outputs a probability for each class; the larger one is the prediction and its value is the confidence.
3. `recommend(label, confidence)` checks R1 to R5 in order and returns the first match.
4. The web app or `main.py` shows the prediction, confidence, rule, risk level and advice.

## 6. User interface (web app)

| Section | What the user can do |
|---|---|
| Screen a patient | Pick a sample patient and edit the 30 values (in three tabs: Average, Variation, Worst case, each with a plain-English meaning). The Result panel beside the tables updates instantly: colour-coded risk box, prediction, confidence, rule fired and a probability chart |
| Batch screening (CSV) | Download a sample file, upload a CSV, see results for every patient and a risk summary, download the results |
| Model comparison | See the metrics table, cross-validation table, bar chart and confusion matrices |
| How it works | Read the plain-language explanation, the five rules and the Decision Tree's learned rules |

The header with the four section buttons is fixed at the top while the page scrolls beneath it (a soft shadow shows that there is more content below). The sidebar lets the user switch the model. The footer states that the system is built on a public dataset and is not clinically validated. Colours and settings are kept in `.streamlit/config.toml`.

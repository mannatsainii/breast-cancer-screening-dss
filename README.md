# Breast Cancer Screening Decision Support System

**AI Lab mini project (course 18B1WCI772) by Mannat Saini**

A small program that looks at 30 measurements of a breast tumour sample, predicts whether the tumour is
**Malignant** (cancer) or **Benign** (not cancer), says how sure it is, and then gives a **risk level and a
recommended next step**.

In one sentence: three machine learning models learn from 455 patient records, the best one is chosen, and
five simple IF-THEN rules turn its prediction into advice a person can understand.

You can use it in two ways:

- **Web app (recommended):** opens in your browser. Pick a patient, change any measurement, upload a file of
  patients, compare the models.
- **Command line:** prints the same results in the terminal.

---

## 1. What you need before you start (prerequisites)

You need three things installed. Everything is free.

| What | Why | Where to get it |
|---|---|---|
| **Python 3.9 or newer** | The program is written in Python | https://www.python.org/downloads/ |
| **VS Code** | A friendly editor with a built-in terminal | https://code.visualstudio.com/ |
| **Git** (only if you want to clone from GitHub) | Downloads the project from GitHub | https://git-scm.com/downloads |

You also need an internet connection for the first setup (to download the libraries).

**Important when installing Python on Windows:** on the first installer screen, tick the box
**"Add python.exe to PATH"** before clicking Install. If you forget, the `python` command will not work.

**Check that everything is installed.** Open VS Code, then the menu **Terminal > New Terminal**, and type:

```
python --version
git --version
```

Each should print a version number (for example `Python 3.12.4`). If you see "not recognised" or "not found",
that program is not installed correctly: reinstall it and restart VS Code.

> **What is a terminal?** It is a text window where you type commands and press Enter. VS Code has one
> built in at the bottom of the window.

---

## 2. Get the project onto your computer

Choose **one** of the two options.

### Option A: Download as a ZIP (easiest, no Git needed)

1. On the GitHub page of this project, click the green **Code** button, then **Download ZIP**.
2. Find the downloaded file, right-click it, and choose **Extract All**.
3. Remember where the extracted folder `breast-screening-dss` is (for example on your Desktop).

### Option B: Clone with Git

In the VS Code terminal, go to the folder where you want the project (for example the Desktop) and clone it:

```
cd Desktop
git clone https://github.com/YOUR-USERNAME/breast-screening-dss.git
```

Replace `YOUR-USERNAME` with the GitHub username that owns the project. This creates a folder called
`breast-screening-dss`.

### Open the project in VS Code

1. In VS Code choose **File > Open Folder**.
2. Select the `breast-screening-dss` folder and click **Select Folder**.
3. If VS Code asks "Do you trust the authors?", click **Yes, I trust the authors**.
4. Open a terminal inside it with **Terminal > New Terminal**. The terminal path should end with
   `breast-screening-dss`.

---

## 3. First-time setup (do this once)

Type each command in the terminal, press Enter, and wait for it to finish before typing the next.

**Step 1: create a private Python environment for this project**

```
python -m venv .venv
```

**Step 2: switch it on**

- Windows: `.venv\Scripts\activate`
- Mac or Linux: `source .venv/bin/activate`

You should now see `(.venv)` at the start of the terminal line. That means it is switched on.

**Step 3: install the libraries the project needs** (takes 1 to 3 minutes)

```
pip install -r requirements.txt
```

When it finishes you will see "Successfully installed ...". Lines about a new pip version are normal; ignore them.

---

## 4. Run the web app

```
streamlit run app.py
```

- The first time, Streamlit may ask for an email address. **Just press Enter** to skip it.
- Your browser opens at `http://localhost:8501`. If it does not, copy that address into your browser.
- To stop the app, click the terminal and press `Ctrl + C`.

### Next time you want to run it

You do not repeat the setup. Open the folder in VS Code, open a terminal, then:

```
.venv\Scripts\activate
streamlit run app.py
```

(On Mac or Linux use `source .venv/bin/activate` for the first line.)

---

## 5. How to use the app (a 1-minute tour)

The header with the four section buttons stays at the top while you scroll.

| Section | What to do |
|---|---|
| **Screen a patient** | Choose a patient under "Start from". The **Result** appears instantly on the left. Change any number in the tables on the right and the result updates by itself. Try **Test patient #3**: the model is unsure, so the advice is "Inconclusive". |
| **Batch screening** | Click "Download a sample CSV", then upload that same file. You get a result for every patient and can download the results. |
| **Model comparison** | See how the three models scored (accuracy, precision, recall), the cross-validation check and the confusion matrices. |
| **How it works** | A plain-language picture of the steps and the five rules. |

The sidebar on the left lets you switch which model is used. The default (SVM) is the best one.

---

## 6. Other commands

```
python main.py               # command-line version: compares models and shows 5 demo patients
python main.py --patient 7   # advice for one test patient (number 0 to 113)
python -m pytest             # run the 22 automated tests (all should pass)
```

`python main.py` also saves files in the `results/` folder: `model_comparison.csv`, `cross_validation.csv`,
`confusion_matrix.png` and `decision_tree_rules.txt`.

---

## 7. If something goes wrong

| Problem | Fix |
|---|---|
| `python` is not recognised | Python is not installed or "Add to PATH" was not ticked. Reinstall Python and tick it. Restart VS Code. |
| PowerShell says "running scripts is disabled" when activating | In the terminal run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then run the activate command again. Or open a Command Prompt terminal (the small arrow next to the **+** in the terminal panel) and try again. |
| `streamlit` is not recognised | The environment is not switched on. Run the activate command (Step 2) and try again. You can also use `python -m streamlit run app.py`. |
| No `(.venv)` at the start of the line | Run the activate command from Step 2 again. |
| Port already in use | Another copy is still running. Close it with `Ctrl + C`, or run `streamlit run app.py --server.port 8502`. |
| `pip install` fails with a network error | Check your internet connection and run the command again. |
| The page looks old after changing code | Press `R` in the browser tab, or stop with `Ctrl + C` and run again. |

---

## 8. What is inside the project

```
app.py              the web app
main.py             the command-line version
requirements.txt    list of libraries to install
src/data.py         loads and splits the dataset
src/features.py     plain-English meaning of the 30 measurements
src/model.py        trains, tests and cross-validates the 3 models
src/screening.py    runs a model on patients and applies the rules
src/advisor.py      the five IF-THEN rules (the expert system)
tests/              automated tests
docs/               all documentation (see below)
results/            tables and pictures created by main.py
.streamlit/         the look of the web app (colours, settings)
```

## 9. Documentation

Read in this order if you are new:

1. [Glossary and Viva Script](docs/06_Glossary_and_Viva_Script.md): every term explained in one or two lines, plus a word-for-word explanation you can say aloud
2. [Project Report](docs/04_Project_Report.md): the full college-style report
3. [Software Requirements Specification](docs/01_SRS.md)
4. [Design Document](docs/02_Design.md)
5. [Testing Document](docs/03_Testing.md)
6. [Viva Questions and Answers](docs/05_Viva_QA.md)
7. [Screenshot guide for the report](docs/images/README.md)

## 10. Syllabus coverage

| Lab experiment | Where in this project |
|---|---|
| 6: Classification | Decision Tree, KNN and SVM compared, with 5-fold cross-validation (`src/model.py`) |
| 9: Expert system | IF-THEN rules R1 to R5 (`src/advisor.py`) |
| 10: Decision support mini project | The whole system, evaluated in `docs/04_Project_Report.md` |

## 11. About the data

The data is the Wisconsin Diagnostic Breast Cancer dataset: 569 patients, 30 measurements each, built into
scikit-learn, so nothing needs to be downloaded separately. This project is academic work and has not been
clinically validated.

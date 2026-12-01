# Screenshots for the report

Save each screenshot in this folder using **exactly** these file names. Then, in
`docs/04_Project_Report.md`, replace each grey placeholder box with the line shown in that box,
for example `![Figure 5.1](images/fig_5_1_single_urgent.png)`.

| File name | What to capture | Where the app is |
|---|---|---|
| `fig_4_1_architecture.png` | The architecture diagram from `docs/02_Design.md` (open that file on GitHub, the diagram is drawn automatically; screenshot it) | GitHub |
| `fig_5_1_single_urgent.png` | "Screen a patient" with **Test patient #0**: red URGENT box, Malignant, 100%, rule R2 | Screen a patient |
| `fig_5_2_single_inconclusive.png` | "Screen a patient" with **Test patient #3**: blue INCONCLUSIVE box, Benign, 56%, rule R1 | Screen a patient |
| `fig_5_3_validation_error.png` | Type a negative number in any measurement: the red error message appears | Screen a patient |
| `fig_5_4_batch_results.png` | Batch screening after uploading the sample CSV: counts, table and download button | Batch screening |
| `fig_5_5_batch_error.png` | Batch screening after uploading a CSV with columns deleted: the red "Missing ... column(s)" message | Batch screening |
| `fig_5_6_how_it_works.png` | The "How it works" section with the four cards and the five rules | How it works |
| `fig_5_7_terminal_output.png` | The terminal after running `python main.py` (comparison tables and demo patients) | VS Code terminal |
| `fig_6_1_pytest.png` | The terminal after running `python -m pytest` showing `22 passed` | VS Code terminal |
| `fig_7_1_model_comparison.png` | Model comparison: metrics table, highlighted best scores and the bar chart | Model comparison |
| `fig_7_2_confusion_matrices.png` | Model comparison, scrolled down: the three confusion matrices | Model comparison |
| `fig_7_3_cross_validation.png` | Model comparison: the cross-validation table | Model comparison |
| `fig_7_4_tree_rules.png` | `results/decision_tree_rules.txt` opened in VS Code (first 15 lines) | VS Code |
| `fig_a_1_github_repo.png` | Your GitHub repository home page showing the files and README | GitHub |

Tip: on Windows press `Windows + Shift + S` to take a screenshot of part of the screen.

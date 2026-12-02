# Week 7 — Second Modeling Approach: Histogram Gradient Boosting

## Week 7 files

- `Src/week7_src_hist_gradient_boosting.py` and `Notebooks/week07/week7_notebook_model_training_tuning.ipynb`: source code and notebook for histogram gradient boosting training and tuning.
- `Notebooks/week07/Executed/week7_notebook_model_training_tuning.ipynb` and `Notebooks/week07/Executed/week7_notebook_model_training_tuning.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week07/tables/` and `Reports/week07/figures/`: result tables and figures for histogram gradient boosting training and tuning.
- `Reports/week07/week7_report_second_modeling_approach.docx` and `.pdf`: formatted written report.
- `Models/week7/`: selected model and model manifest.
- `tests/test_week7_smoke.py`: synthetic smoke test for the weekly workflow.
- `requirements.txt`: project dependencies.
- `Reports/week07/week7_verified_results_for_report.md`: recorded results and supporting evidence.

## Modeling design and verified results

- **Method**: Histogram Gradient Boosting Regression, a nonlinear ensemble of decision trees using Week 5 `PC1`/`PC2` predictors.
- **Hyperparameter variants**:
  - `HGB_A` — learning_rate = 0.05, max_iter = 100, max_leaf_nodes = 15.
  - `HGB_B` — learning_rate = 0.05, max_iter = 250, max_leaf_nodes = 15.
  - `HGB_C` — learning_rate = 0.05, max_iter = 250, max_leaf_nodes = 31.
- **Fixed hyperparameters**: min_samples_leaf = 50, l2_regularization = 1.0, random_state = 42, and early_stopping = False.
- **Metrics**: training and validation MAE, RMSE, and R² on the original passenger-count scale, with a 0-passenger prediction floor.
- **Winner criterion**: *lowest validation MAE*, then validation RMSE, followed by the simpler leaf/iteration configuration for exact ties.
- **Model complexity**: HGB_A versus HGB_B evaluates additional boosting iterations; HGB_B versus HGB_C evaluates greater tree complexity.
- **Test set**: not scored, searched, or used for fitting or model selection; reserved for later final evaluation.
- **Full data**: Week 5 small samples are **not** used. Week 7 reconstructs the full Week 5 PCA transformations through the Week 6 source and original `Data/raw` BTS archives, preserving the Week 3 chronological 70%/15%/15% forecast-month split.
- **Week 6 benchmark**: Ridge_A (α = 1), with validation MAE of 3,257.18 passengers, provides a reference for comparing the new modeling approach.
- **Selection.** HGB_C, with 250 iterations and up to 31 leaves, has the lowest validation MAE. HGB_B has slightly lower validation root mean squared error (RMSE).

| Candidate | Training MAE | Validation MAE | Validation RMSE |
| --- | ---: | ---: | ---: |
| HGB_A | 1,180.22 | 1,179.31 | 2,060.22 |
| HGB_B | 1,164.08 | 1,163.47 | 2,050.41 |
| HGB_C | 1,159.02 | 1,161.07 | 2,051.79 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\week6_src_ridge_models.py
   Test-Path .\Src\week7_src_hist_gradient_boosting.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week07\week7_notebook_model_training_tuning.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week7_src_hist_gradient_boosting.py
   ```

   To check the workflow on synthetic data before the BTS run, execute:

   ```powershell
   python .\tests\test_week7_smoke.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week07/week7_notebook_model_training_tuning.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 7 checks passed.` and `===== WEEK 7 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week07/Executed/week7_notebook_model_training_tuning.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week07/Executed/week7_notebook_model_training_tuning.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week7_src_hist_gradient_boosting.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week07\tables -File
   Get-ChildItem .\Reports\week07\figures -File
   Get-ChildItem .\Models\week7 -File
   Import-Csv .\Reports\week07\tables\week7_three_model_comparison.csv | Format-Table -AutoSize
   Get-Content .\Reports\week07\week7_verified_results_for_report.md
   ```

## Interpretation safeguards

- Rank candidates using the specified MAE criterion. RMSE gives larger misses more weight and can favor a different candidate.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
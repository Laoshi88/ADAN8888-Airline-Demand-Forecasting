# Week 6 — First Modeling Approach: Ridge Regression

## Week 6 files

- `Src/week6_src_ridge_models.py` and `Notebooks/week06/week6_notebook_ridge_model_training.ipynb`: source code and notebook for Ridge regression training and validation.
- `Notebooks/week06/Executed/week6_notebook_ridge_model_training.ipynb` and `Notebooks/week06/Executed/week6_notebook_ridge_model_training.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week06/tables/` and `Reports/week06/figures/`: result tables and figures for Ridge regression training and validation.
- `Reports/week06/week6_report_first_modeling_approach.docx` and `.pdf`: formatted written report.
- `Models/week6/`: selected model and model manifest.
- `requirements.txt`: project dependencies.
- `Reports/week06/week6_verified_results_for_report.md`: recorded results and supporting evidence.

## Modeling design and verified results

- **Method**: Ridge regression, a regularized linear regression on Week 5 `PC1`/`PC2`.
- **Hyperparameter variants**: alpha = 1, 10,000, and 1,000,000.
- **Metrics**: training and validation MAE, RMSE, and R² on passenger scale, with a 0-passenger prediction floor.
- **Winner criterion**: *lowest validation MAE*, then validation RMSE, then smaller alpha for exact ties.
- **Test set**: not scored, searched or used for fitting; saved for later final evaluation.
- **Full data**: Week 5 small samples are **not** used; Week 6 reconstructs the full Week 5 transformations from the original `Data/raw` annual BTS archives. This ensures the 70/15/15 chronological forecasting design carries through from Week 3.
- **Selection.** Ridge_A (alpha = 1) has the lowest validation MAE. Raising alpha to 1,000,000 increases error on both partitions.

| Candidate | Training MAE | Validation MAE | Validation RMSE |
| --- | ---: | ---: | ---: |
| Ridge_A | 3,331.96 | 3,257.18 | 5,887.10 |
| Ridge_B | 3,332.43 | 3,259.03 | 5,890.28 |
| Ridge_C | 3,395.14 | 3,418.39 | 6,163.44 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\week6_src_ridge_models.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week06\week6_notebook_ridge_model_training.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week6_src_ridge_models.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week06/week6_notebook_ridge_model_training.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 6 checks passed.` and `===== WEEK 6 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week06/Executed/week6_notebook_ridge_model_training.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week06/Executed/week6_notebook_ridge_model_training.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week6_src_ridge_models.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week06\tables -File
   Get-ChildItem .\Reports\week06\figures -File
   Get-ChildItem .\Models\week6 -File
   Import-Csv .\Reports\week06\tables\week6_models_metrics_comparison.csv | Format-Table -AutoSize
   Get-Content .\Reports\week06\week6_verified_results_for_report.md
   ```

## Interpretation safeguards

- These are training and validation results. The test period stays reserved for the Week 9 selection lock.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
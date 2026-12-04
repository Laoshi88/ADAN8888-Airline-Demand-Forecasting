# Week 9 — Select the Winning Model

## Week 9 files

- `Src/week9_src_select_and_final_test.py` and `Notebooks/week09/week9_notebook_select_winner_final_test.ipynb`: source code and notebook for validation-based model selection and final test scoring.
- `Notebooks/week09/Executed/week9_notebook_select_winner_final_test.ipynb` and `Notebooks/week09/Executed/week9_notebook_select_winner_final_test.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week09/tables/` and `Reports/week09/figures/`: result tables and figures for validation-based model selection and final test scoring.
- `Reports/week09/week9_report_select_winning_model.docx` and `.pdf`: formatted written report.
- `Models/week9/`: selection manifest identifying the saved Week 8 estimator.
- `Reports/week09/tables/week9_verified_prior_week6_to_week8_metrics.csv` and `Reports/week09/figures/reference/`: reference scores and figures from earlier validation runs.
- `tests/test_week9_smoke.py`: synthetic smoke test for the weekly workflow.
- `requirements.txt` and `requirements_week09_additions.txt`: project dependencies.
- `Reports/week09/tables/week9_selection_lock.json` and `Reports/week09/tables/week9_test_winner_summary.json`: frozen selection and saved final evaluation.
- `Reports/week09/week9_verified_results_for_report.md`: recorded results and supporting evidence.

## Modeling design and verified results

- **Selection rule.** Rank the nine Ridge, boosting, and neural network candidates using validation results. Lock MLP_B before evaluating the saved Week 8 estimator on the test partition.
- **Final evaluation.** The selected model achieved a test MAE of 1,122.50 passengers across 264,291 observations. The saved result is reused on subsequent runs.

| Selected model | Training MAE | Validation MAE | Historical test MAE |
| --- | ---: | ---: | ---: |
| MLP_B | 1,161.63 | 1,143.20 | 1,122.50 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\week6_src_ridge_models.py
   Test-Path .\Src\week8_src_mlp_neural_network.py
   Test-Path .\Src\week9_src_select_and_final_test.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week09\week9_notebook_select_winner_final_test.ipynb
   Test-Path .\Models\week8\week8_selected_mlp_neural_network.joblib
   Test-Path .\Reports\week06\tables\week6_models_metrics_comparison.csv
   Test-Path .\Reports\week07\tables\week7_three_model_comparison.csv
   Test-Path .\Reports\week08\tables\week8_three_model_comparison.csv
   Test-Path .\Reports\week09\tables\week9_verified_prior_week6_to_week8_metrics.csv
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the environment that produced the saved Week 8 estimator. Keep its scikit-learn version when installing missing dependencies.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip install -r .\requirements_week09_additions.txt
   python -m pip check
   python -m py_compile .\Src\week9_src_select_and_final_test.py
   ```

   To check the workflow on synthetic data before the BTS run, execute:

   ```powershell
   python .\tests\test_week9_smoke.py
   ```

3. **Verify the validation selection.** The validation-only command compares the nine candidates before test scoring. Confirm that the lock identifies `MLP_B`.

   ```powershell
   python .\Src\week9_src_select_and_final_test.py --validation-only
   Get-Content .\Reports\week09\tables\week9_selection_lock.json
   ```

4. **Execute the notebook in VS Code.** Open `Notebooks/week09/week9_notebook_select_winner_final_test.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 9 checks passed.` and `===== WEEK 9 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week09/Executed/week9_notebook_select_winner_final_test.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week09/Executed/week9_notebook_select_winner_final_test.pdf`.

5. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week9_src_select_and_final_test.py
   ```

6. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week09\tables -File
   Get-ChildItem .\Reports\week09\figures -File
   Get-ChildItem .\Models\week9 -File
   Import-Csv .\Reports\week09\tables\week9_winner_train_validation_test_metrics.csv | Format-Table -AutoSize
   Import-Csv .\Reports\week09\tables\week9_nine_model_comparison.csv | Format-Table -AutoSize
   Get-Content .\Reports\week09\tables\week9_test_winner_summary.json
   Get-Content .\Reports\week09\week9_verified_results_for_report.md
   ```

## Interpretation safeguards

- Keep the selection lock and saved final evaluation together. The historical reference figures illustrate earlier validation results. Synthetic smoke-test scores are solely for checking code behavior.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
# Week 10 — Data-Centric AI

## Week 10 files

- `Src/week10_src_data_enhancement_error_analysis_refit.py` and `Notebooks/week10/week10_notebook_data_centric_ai.ipynb`: source code and notebook for training-error analysis and neural network refitting.
- `Notebooks/week10/Executed/week10_notebook_data_centric_ai.ipynb` and `Notebooks/week10/Executed/week10_notebook_data_centric_ai.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week10/tables/` and `Reports/week10/figures/`: result tables and figures for training-error analysis and neural network refitting.
- `Reports/week10/week10_report_data_centric_ai.docx` and `.pdf`: formatted written report.
- `Data/processed/week10/`: processed data samples for the chronological partitions.
- `Models/week10/`: selected model and model manifest.
- `tests/test_week10_smoke.py`: synthetic smoke test for the weekly workflow.
- `requirements.txt` and `requirements_week10_additions.txt`: project dependencies.
- `Models/week10/week10_selected_enhanced_mlp_bundle.joblib`: selected estimator and its preprocessing bundle.
- `Reports/week10/week10_verified_results_for_report.md`: recorded results and supporting evidence.

## Modeling design and verified results

- **Baseline.** Retain the Week 9 MLP_B hidden layers (64 and 32 units) and compare three feature sets against the original two PCA inputs.
- **Validation decision.** The 16-input temporal model lowers validation MAE from 1,143.20 to 809.33 passengers. Adding quality features (30 inputs) or route and seasonal context (38 inputs) raises it to 819.80 and 870.35, respectively.
- **Historical evaluation.** After locking the temporal model, evaluate it on the previously examined test period. Its historical test MAE is 790.29 passengers.

| Selected model | Training MAE | Validation MAE | Historical test MAE |
| --- | ---: | ---: | ---: |
| MLP_B_temporal | 808.17 | 809.33 | 790.29 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\week6_src_ridge_models.py
   Test-Path .\Src\week8_src_mlp_neural_network.py
   Test-Path .\Src\week10_src_data_enhancement_error_analysis_refit.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week10\week10_notebook_data_centric_ai.ipynb
   Test-Path .\Models\week8\week8_selected_mlp_neural_network.joblib
   Test-Path .\Models\week9\week9_final_model_manifest.json
   Test-Path .\Reports\week09\tables\week9_selection_lock.json
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the environment that produced the saved Week 8 estimator. Keep its scikit-learn version when installing missing dependencies.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip install -r .\requirements_week10_additions.txt
   python -m pip check
   python -m py_compile .\Src\week10_src_data_enhancement_error_analysis_refit.py
   ```

   To check the workflow on synthetic data before the BTS run, execute:

   ```powershell
   python .\tests\test_week10_smoke.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week10/week10_notebook_data_centric_ai.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 10 checks passed.` and `===== WEEK 10 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week10/Executed/week10_notebook_data_centric_ai.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week10/Executed/week10_notebook_data_centric_ai.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week10_src_data_enhancement_error_analysis_refit.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week10\tables -File
   Get-ChildItem .\Reports\week10\figures -File
   Get-ChildItem .\Data\processed\week10 -File
   Get-ChildItem .\Models\week10 -File
   Import-Csv .\Reports\week10\tables\week10_train_validation_test_metrics.csv | Format-Table -AutoSize
   Import-Csv .\Reports\week10\tables\week10_incremental_ablation.csv | Format-Table -AutoSize
   Get-Content .\Reports\week10\tables\week10_selection_lock.json
   Get-Content .\Reports\week10\tables\week10_final_test_result.json
   Get-Content .\Reports\week10\week10_verified_results_for_report.md
   ```

## Interpretation safeguards

- Week 10 synthetic smoke test is separate from this official BTS run; **only the recorded BTS outputs** are used in the report.
- An enhancement is not necessarily beneficial; the additional quality and route/seasonality stages made validation MAE worse compared with temporal history alone.
- The winning temporal stage has a larger input layer and more trainable weights than the original model despite the same hidden-layer architecture.
- Training errors are diagnostic; production readiness requires as-of availability, business thresholds, and new prospective validation.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
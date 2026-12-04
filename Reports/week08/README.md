# Week 8 — Third Modeling Approach: Multilayer Perceptron

## Week 8 files

- `Src/week8_src_mlp_neural_network.py` and `Notebooks/week08/week8_notebook_mlp_model_training_tuning.ipynb`: source code and notebook for neural network training and tuning.
- `Notebooks/week08/Executed/week8_notebook_mlp_model_training_tuning.ipynb` and `Notebooks/week08/Executed/week8_notebook_mlp_model_training_tuning.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week08/tables/` and `Reports/week08/figures/`: result tables and figures for neural network training and tuning.
- `Reports/week08/week8_report_third_modeling_approach.docx` and `.pdf`: formatted written report.
- `Models/week8/`: selected model and model manifest.
- `tests/test_week8_smoke.py`: synthetic smoke test for the weekly workflow.
- `requirements.txt` and `requirements_week08_additions.txt`: project dependencies.
- `Reports/week08/week8_verified_results_for_report.md`: recorded results and supporting evidence.

## Modeling design and verified results

- **Method**: feedforward Multi-Layer Perceptron neural-network regression (`MLPRegressor`) on Week 5 `PC1`/`PC2`. A third model family distinct from Weeks 6–7.
- **Three hyperparameter variants**: `MLP_A` hidden layers `(32,16)`, `MLP_B` `(64,32)`, and `MLP_C` `(64,32,16)`.
- **Fixed settings**: ReLU, Adam solver, `alpha=0.001`, `learning_rate_init=0.001`, `batch_size=4096`, `max_iter=45`, `random_state=42`, `early_stopping=False`.
- **Training-fitted preprocessing**: `StandardScaler` for PC1/PC2 and separate training-fitted target `StandardScaler` inside `TransformedTargetRegressor`. Week 5 prior transformation remains training-fitted too.
- **Metrics**: Training and validation MAE, RMSE, R² on the passenger-count scale (R² is unitless), with zero floor for negative predicted passenger counts.
- **Winner criterion**: *lowest validation MAE*, then validation RMSE, then fewer trainable parameters for exact ties. No training/validation data combined for fitting in Week 8.
- **Test set**: not used or evaluated; saved for a later final model assessment after model selection.
- **Full data**: Uses the original BTS `Data/raw/` ZIPs and the full Week 5 PCA pipeline via Week 6's adapter. It does **not** evaluate only Week 5 sample/preview rows.
- **Week 7 reference**: HGB_C had a validation MAE of 1,161.07 passengers. This is a reference only; it must not change the Week 8 three-way selection.
- **Computing**: scikit-learn's MLP uses CPU (no GPU support). The full-data training may be compute-intensive.
- **Selection.** MLP_B, with hidden layers of 64 and 32 units, has the lowest validation MAE. MLP_C reduces training error further, but its validation error increases.

| Candidate | Training MAE | Validation MAE | Validation RMSE |
| --- | ---: | ---: | ---: |
| MLP_A | 1,171.37 | 1,171.51 | 2,019.43 |
| MLP_B | 1,161.63 | 1,143.20 | 1,988.78 |
| MLP_C | 1,159.01 | 1,149.90 | 1,999.78 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\week6_src_ridge_models.py
   Test-Path .\Src\week8_src_mlp_neural_network.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week08\week8_notebook_mlp_model_training_tuning.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip install -r .\requirements_week08_additions.txt
   python -m pip check
   python -m py_compile .\Src\week8_src_mlp_neural_network.py
   ```

   To check the workflow on synthetic data before the BTS run, execute:

   ```powershell
   python .\tests\test_week8_smoke.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week08/week8_notebook_mlp_model_training_tuning.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 8 checks passed.` and `===== WEEK 8 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week08/Executed/week8_notebook_mlp_model_training_tuning.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week08/Executed/week8_notebook_mlp_model_training_tuning.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week8_src_mlp_neural_network.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week08\tables -File
   Get-ChildItem .\Reports\week08\figures -File
   Get-ChildItem .\Models\week8 -File
   Import-Csv .\Reports\week08\tables\week8_three_model_comparison.csv | Format-Table -AutoSize
   Get-Content .\Reports\week08\week8_verified_results_for_report.md
   ```

## Interpretation safeguards

- Use validation results to choose the architecture. The saved estimator and its compatible software environment are needed for the Week 9 evaluation.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
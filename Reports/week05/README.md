# Week 5 — Engineer Features and Reduce Dimensionality

## Week 5 files

- `Src/week5_src_features_dimensionality.py` and `Notebooks/week05/week5_notebook_features_dimensionality.ipynb`: source code and notebook for feature engineering and principal component analysis.
- `Notebooks/week05/Executed/week5_notebook_features_dimensionality.ipynb` and `Notebooks/week05/Executed/week5_notebook_features_dimensionality.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week05/tables/` and `Reports/week05/figures/`: result tables and figures for feature engineering and principal component analysis.
- `Reports/week05/week5_report_engineer_features_and_reduce_dimensionality.docx` and `.pdf`: formatted written report.
- `Data/processed/week5/`: processed data samples for the chronological partitions.
- `requirements.txt`: project dependencies.
- `Reports/week05/week5_submission_checklist.md`: final artifact checks.

## Modeling design and verified results

- **Feature design.** Add seats per flight, passengers per flight, unused seats, and passenger-miles to five original numeric predictors.
- **Dimensionality reduction.** Fit principal component analysis (PCA) on training data. PC1 and PC2 supply the common inputs for Weeks 6–8.

The pipeline reconstructs the Week 3 partitions using the same eligibility and forecast-month rules. PCA excludes the target. No synthetic observations are generated.

| Training PCA result | Value |
| --- | ---: |
| Nonconstant input features | 9 |
| Variance captured by two components | 91.562% |
| Components needed for 95% variance | 4 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week5_src_features_dimensionality.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week05\week5_notebook_features_dimensionality.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week5_src_features_dimensionality.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week05/week5_notebook_features_dimensionality.ipynb`, select the Week 4 Python kernel, and choose **Run All**. The last cell should print `All Week 5 checks passed.` and `===== WEEK 5 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week05/Executed/week5_notebook_features_dimensionality.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week05/Executed/week5_notebook_features_dimensionality.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week5_src_features_dimensionality.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week05\tables -File
   Get-ChildItem .\Reports\week05\figures -File
   Get-ChildItem .\Data\processed\week5 -File
   Import-Csv .\Reports\week05\tables\week5_component_summary.csv | Format-Table -AutoSize
   ```

## Interpretation safeguards

- PCA retains input variance, not necessarily predictive signal. Compare against the Week 4 representation in later modeling.
- High-volume markets, data gaps, and the COVID-era demand shock should not be erased by synthetic samples or automated outlier deletion.
- The feature inputs depend on completed month *t* aggregates being available before forecasting *t+1*. Official BTS reporting latency is an operational constraint for deployment.
- Large full-split CSV exports are deliberately omitted from GitHub; raw official archives and reproducible code remain the source of truth.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
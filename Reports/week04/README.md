# Week 4 — Prepare Model-Ready Data

## Week 4 files

- `Src/week4_src_model_ready.py` and `Notebooks/week04/week4_notebook_model_ready.ipynb`: source code and notebook for preprocessing and feature quality checks.
- `Notebooks/week04/Executed/week4_notebook_model_ready.ipynb` and `Notebooks/week04/Executed/week4_notebook_model_ready.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week04/tables/` and `Reports/week04/figures/`: result tables and figures for preprocessing and feature quality checks.
- `Reports/week04/week4_report_notebook_model_ready.docx` and `.pdf`: formatted written report.
- `Data/processed/week4/`: processed data samples for the chronological partitions.
- `requirements.txt`: project dependencies.

## Modeling design and verified results

- **Training-only preprocessing.** Fit imputation medians, category frequencies, and scaling parameters on training rows. Apply the fitted values to validation and test rows.
- **Demand history.** Construct one- and two-month passenger lags and a three-month rolling mean using exact calendar months. Retain missing-history indicators.
- **Quality checks.** All 12 checks passed. Each partition retained every eligible row, with observed targets and finite model inputs throughout.

| Partition | Rows retained | Quality checks passed |
| --- | ---: | ---: |
| Training | 1,062,603 | 4 of 4 |
| Validation | 239,395 | 4 of 4 |
| Test | 264,291 | 4 of 4 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\week4_src_model_ready.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week04\week4_notebook_model_ready.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week4_src_model_ready.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week04/week4_notebook_model_ready.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 4 checks passed.` and `===== WEEK 4 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week04/Executed/week4_notebook_model_ready.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week04/Executed/week4_notebook_model_ready.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week4_src_model_ready.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week04\tables -File
   Get-ChildItem .\Reports\week04\figures -File
   Get-ChildItem .\Data\processed\week4 -File
   Import-Csv .\Reports\week04\tables\week4_data_quality_checks.csv | Format-Table -AutoSize
   ```

## Interpretation safeguards

- Keep the raw target and its log-transformed alternative out of the predictors. A zero frequency identifies an unseen category when the training map is applied to a holdout.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
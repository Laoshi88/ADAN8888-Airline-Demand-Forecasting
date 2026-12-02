# Week 3 — Perform Exploratory Data Analysis

## Week 3 files

- `Src/week3_src_eda_split.py` and `Notebooks/week03/week3_notebook_eda_split.ipynb`: source code and notebook for training-period exploration and chronological splitting.
- `Notebooks/week03/Executed/week3_notebook_eda_split.ipynb` and `Notebooks/week03/Executed/week3_notebook_eda_split.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week03/tables/` and `Reports/week03/figures/`: result tables and figures for training-period exploration and chronological splitting.
- `Reports/week03/week3_report_perform_exploratory_data_analysis.docx` and `.pdf`: formatted written report.
- `requirements.txt`: project dependencies.

## Modeling design and verified results

- **Partition design.** Order the 1,566,289 target-eligible observations by forecast month. Assign each month to one partition and use training observations for exploratory analysis.
- **Demand distribution.** Training demand has a mean of 5,048.63 passengers and a median of 2,479. Current-month passengers have the strongest numeric correlation with next-month demand (Pearson r = 0.977).
- **Route history.** In training, 55,165 observations follow a gap longer than one month.

| Partition | First forecast month | Last forecast month | Rows |
| --- | ---: | ---: | ---: |
| Training | 2015-02 | 2022-12 | 1,062,603 |
| Validation | 2023-01 | 2024-08 | 239,395 |
| Test | 2024-09 | 2026-05 | 264,291 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\week3_src_eda_split.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week03\week3_notebook_eda_split.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week3_src_eda_split.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week03/week3_notebook_eda_split.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell should print `All Week 3 checks passed.` and `===== WEEK 3 END =====`. Use **File → Save As** to save the executed copy as `Notebooks/week03/Executed/week3_notebook_eda_split.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week03/Executed/week3_notebook_eda_split.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week3_src_eda_split.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week03\tables -File
   Get-ChildItem .\Reports\week03\figures -File
   Import-Csv .\Reports\week03\tables\week3_split_summary.csv | Format-Table -AutoSize
   ```

## Interpretation safeguards

- The approximate 70/15/15 allocation applies to forecast months. Differences in monthly coverage produce different shares of rows. Keep later periods outside exploratory preprocessing decisions.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
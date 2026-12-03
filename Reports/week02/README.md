# Week 2 — Ingest and Explore the Dataset

## Week 2 files

- `Src/week2_src_t100_ingest_explore.py` and `Notebooks/week02/week2_notebook_t100_ingest_explore.ipynb`: source code and notebook for T-100 ingestion and monthly aggregation.
- `Notebooks/week02/Executed/week2_notebook_t100_ingest_explore.ipynb` and `Notebooks/week02/Executed/week2_notebook_t100_ingest_explore.pdf`: executed notebook and PDF with saved cell outputs.
- `Reports/week02/tables/` and `Reports/week02/figures/`: result tables and figures for T-100 ingestion and monthly aggregation.
- `Reports/week02/week2_report_dataset_ingestion_and_exploration.docx` and `.pdf`: formatted written report.
- `requirements.txt`: project dependencies.

## Modeling design and verified results

- **Source records.** The 12 BTS archives contain 4,512,207 selected raw records. Filtering to scheduled passenger service (Class F) retains 3,396,473.
- **Aggregation.** Combining records by carrier, origin, destination, and month yields 1,882,779 rows and 24 columns across 35,790 directional routes.
- **Target coverage.** An observed passenger count in the exact next calendar month supplies the forecasting target.

| Next-month target | Carrier–route–months |
| --- | ---: |
| Observed | 1,566,289 |
| Missing | 316,490 |

## Step-by-step VS Code / PowerShell workflow

1. **Confirm the files exist.** From the repository root, each file check should return `True`. The raw-data folder should contain 12 annual BTS archives.

   ```powershell
   Test-Path .\Src\week2_src_t100_ingest_explore.py
   Test-Path .\Src\notebook_diagnostics.py
   Test-Path .\Notebooks\week02\week2_notebook_t100_ingest_explore.ipynb
   (Get-ChildItem .\Data\raw\*all_carriers_*.zip -File).Count
   ```

2. **Check dependencies and compile the source.** Use the course Python environment in the VS Code terminal.

   ```powershell
   python -m pip install -r .\requirements.txt
   python -m pip check
   python -m py_compile .\Src\week2_src_t100_ingest_explore.py
   ```

3. **Execute the notebook in VS Code.** Open `Notebooks/week02/week2_notebook_t100_ingest_explore.ipynb`, select the same Python environment used above, and choose **Run All**. The last cell lists the saved tables and figures. Expect seven CSV files and three PNG figures. Use **File → Save As** to save the executed copy as `Notebooks/week02/Executed/week2_notebook_t100_ingest_explore.ipynb`. To create the notebook PDF, export that saved copy to `Notebooks/week02/Executed/week2_notebook_t100_ingest_explore.pdf`.

4. **Alternative: run the standalone script.** To generate the analytical outputs from PowerShell, use this command in place of the notebook run. The executed notebook and its PDF are produced through the notebook workflow.

   ```powershell
   python .\Src\week2_src_t100_ingest_explore.py
   ```

5. **Inspect the generated artifacts.**

   ```powershell
   Get-ChildItem .\Reports\week02\tables -File
   Get-ChildItem .\Reports\week02\figures -File
   Import-Csv .\Reports\week02\tables\week2_output_dataset_profile.csv | Format-Table -AutoSize
   ```

## Interpretation safeguards

- An unobserved next month is a missing target. Filling it with zero would treat a gap in the records as observed zero demand.

## Repository: 
https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting
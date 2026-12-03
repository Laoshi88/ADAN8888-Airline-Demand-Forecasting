# Week 12 — Batch deployment and forecast monitoring

## Week 12 files

- [Written report (PDF)](week12_report_deployment_monitoring.pdf) and [editable Word report](week12_report_deployment_monitoring.docx)
- [Source notebook](../../Notebooks/week12/week12_notebook_batch_deployment.ipynb) and [executed notebook and PDF](../../Notebooks/week12/Executed/)
- [Deployment code](../../Src/week12_src_batch_deployment.py), [pickle and manifest](../../Models/week12/), and [requirements_week12.txt](../../requirements_week12.txt)
- [Unlabeled replay inputs](../../Data/processed/week12/week12_replay_inputs.csv) and [forecast table](tables/week12_replay_predictions.csv)

## Modeling design and verified results

- **Model.** Week 12 packages the retained Week 10 model, `MLP_B_temporal`, with pickle protocol 5.
- **Replay inputs.** The Windows run reloaded the 424,892-byte release and scored five records with four identifiers and sixteen model features.
- **Forecast comparison.** All five forecasts matched their archived Week 11 counterparts within the specified absolute tolerance of 1e-7 passengers. The largest absolute difference was 2.7284841053187847e-12.
- **Input checks.** Both invalid batches (duplicate key and target column) were rejected.

| Carrier | Route | Target month | Forecast passengers |
| --- | --- | --- | ---: |
| WN | DEN–RSW | 2025-04 | 3,259.53 |
| G4 | PIE–XNA | 2025-05 | 1,241.58 |
| MQ | ICT–PHX | 2025-12 | 2,833.26 |
| DL | IAD–DCA | 2026-03 | 680.69 |
| C5 | AMA–IAH | 2026-05 | 3,253.42 |

The CSV supplied with this update transcribes the nine decimal places displayed by the Windows notebook. A local run writes the full floating-point values. The notebook calculated the maximum difference before display rounding.

## Step-by-step VS Code / PowerShell workflow

1. **Check prerequisites.** Open a PowerShell terminal at the repository root. Week 12 uses the frozen Week 10 estimator, the five Week 11 feature rows, and the archived forecasts for those rows. Each file check should return `True`. Use the same kernel as Week 11. The submitted Windows run used Python 3.12.10 and scikit-learn 1.9.0.

   ```powershell
   Test-Path .\requirements_week12.txt
   Test-Path .\Models\week10\week10_selected_enhanced_mlp_bundle.joblib
   Test-Path .\Data\processed\week11\five_random_test_rows.csv
   Test-Path .\Reports\week11\tables\cases.csv
   Test-Path .\Src\week12_src_batch_deployment.py
   Test-Path .\Notebooks\week12\week12_notebook_batch_deployment.ipynb
   ```

   **Check the installed packages.** In the terminal using the same Python interpreter as your notebook kernel, run the command below. It reads all nine pins from the repository-root `requirements_week12.txt` and previews any changes. If every pin is already satisfied, proceed to step 2. The notebook records installed versions and the exporter enforces scikit-learn 1.9.0; the notebook does not install packages.

   ```powershell
   python -m pip install --dry-run -r .\requirements_week12.txt
   ```

   To reproduce the recorded environment when packages are missing or differ, apply the pins in your intended interpreter before running the notebook:

   ```powershell
   python -m pip install -r .\requirements_week12.txt
   ```

2. **Execute the weekly notebook.** To reproduce the run in VS Code, open the [source notebook](../../Notebooks/week12/week12_notebook_batch_deployment.ipynb), select the Week 11 kernel, and choose **Run All**. Use **Save As** to save the executed copy under `Notebooks/week12/Executed/` with the same filename. Export that copy to PDF alongside it. The package already includes the executed notebook and PDF for the submitted Windows run.

   To run from PowerShell instead, activate same Python environment used in Week 11 in the terminal and use its registered Jupyter kernel. The following command uses the default Python 3 kernel; if Week 11 has a named kernel, add `--ExecutePreprocessor.kernel_name=YOUR_KERNEL_NAME`.

   ```powershell
   $weekDir = ".\Notebooks\week12"
   New-Item -ItemType Directory -Force "$weekDir\Executed" | Out-Null
   python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=300 --output-dir "$weekDir\Executed" "$weekDir\week12_notebook_batch_deployment.ipynb"
   ```

3. **Review the completed run.** Open the [executed notebook PDF](../../Notebooks/week12/Executed/week12_notebook_batch_deployment.pdf) for the code and outputs, or the [written report](week12_report_deployment_monitoring.pdf) for the deployment decision and monitoring thresholds. In PowerShell, inspect the five forecasts and compare the saved pickle with its manifest.

   ```powershell
   Import-Csv .\Reports\week12\tables\week12_replay_predictions.csv | Format-Table -AutoSize
   $manifest = Get-Content .\Models\week12\week12_manifest.json -Raw | ConvertFrom-Json
   (Get-FileHash .\Models\week12\week12_model.pkl -Algorithm SHA256).Hash -eq $manifest.pickle_sha256
   python .\tests\test_week12_smoke.py
   ```

   The forecast rows should match the table above to two decimals. The hash comparison should return `True`, and the test should print `Week 12 release smoke test passed.` In the executed notebook, confirm the maximum absolute difference is below `1e-7` passengers and both invalid batches were rejected. The final cell should display `All Week 12 checks passed.` followed by `===== WEEK 12 END =====`.

## Interpretation safeguards

The replay checks packaging and scoring consistency. Historical validation MAE (809.33 passengers) and test MAE (790.29) refer to the earlier full partitions. A monthly planning pilot still requires timestamped releases, an issue cutoff and monitoring after actual passenger counts arrive.

## Repository

[Airline demand forecasting project](https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting)
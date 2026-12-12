# Week 13 — Forecasting next-month airline passengers

The submitted run completed all eight code cells on Windows with Python 3.12.10 and scikit-learn 1.9.0. For an already completed run, go directly to [Review the completed run](#4-review-the-completed-run).

## Week 13 files

| Artifact | What to open |
| --- | --- |
| Written portfolio report | [Editable Word report](week13_portfolio_report.docx) and [six-page PDF](week13_portfolio_report.pdf) |
| End-to-end code | [Source notebook](../../Notebooks/week13/airline_forecasting_lifecycle.ipynb) |
| Completed run | [Executed notebook](../../Notebooks/week13/Executed/airline_forecasting_lifecycle.ipynb) and [code and output PDF](../../Notebooks/week13/Executed/airline_forecasting_lifecycle.pdf) |
| Inputs | [12 BTS annual archives](../../Data/raw/), [release model and manifest](../../Models/week12/), and [unlabeled replay inputs](../../Data/processed/week12/) |
| Dependencies | [Week 13 requirements](../../requirements_week13.txt) |
| Numeric evidence | [Validation](tables/validation.csv), [history groups](tables/history_groups.csv), [monthly alerts](tables/monthly_monitor.csv), [batch predictions](tables/batch_forecasts.csv) and [monitoring figure](figures/monthly_error.png) |

## Modeling design and verified results

The notebook reconstructs the supervised panel directly from BTS records. It fits preprocessing on the training partition, refits the temporal neural network, compares it with two planning benchmarks, tests a training-only mitigation, evaluates the frozen release and applies the deployment contract to five unlabeled rows. Imports reuse the project’s [forecasting modules](../../Src/) and the historical comparison uses the [archived mitigation results](../week11/tables/metrics.csv).

| Check | Windows post-run result |
| --- | --- |
| Source → eligible panel | 4,512,207 records → 1,882,779 carrier–route–months → 1,566,289 eligible cases |
| Training / validation / historical test | 1,062,603 / 239,395 / 264,291 |
| Validation MAE, passengers | Persistence 887.79, seasonal with fallback 1,234.29, fresh and frozen temporal MLP 809.33 (fresh fit: 32 epochs) |
| Mitigation | 151,666 additional training examples in the scarce-history group. Candidate validation MAE rose to 813.94 from 809.33. Retain the original temporal MLP. |
| Frozen historical test | MAE 790.29, RMSE 1,283.12, archived full-partition WAPE 14.44% |
| Missing vs. observed prior-year history | Test WAPE 37.06% vs. 13.48% |
| Operational evidence | Five forecasts matched the archived predictions exactly (maximum absolute difference 0 passengers, tolerance 1e-7). Monthly MAE classifications were 18 green, 3 yellow and 0 red. |

## Step-by-step VS Code / PowerShell workflow

### 1. Check prerequisites

Open the existing checkout in VS Code. Run the following in its PowerShell terminal. If your folder moved, use **File → Open Folder** to open the folder containing the project README and run the commands there.

```powershell
$repo = 'C:\Users\king-\Desktop\Classes\ADAN8888 — Directed Practicum in Analytics\Project Folder - GitHub'
Set-Location -LiteralPath $repo -ErrorAction Stop
git remote get-url origin
(Get-ChildItem .\Data\raw\*.zip).Count
$paths = @(
  'Src/week2_src_t100_ingest_explore.py', 'Src/week3_src_eda_split.py',
  'Src/week5_src_features_dimensionality.py', 'Src/week8_src_mlp_neural_network.py',
  'Src/week10_src_data_enhancement_error_analysis_refit.py', 'Src/week12_src_batch_deployment.py',
  'Models/week12/week12_model.pkl', 'Models/week12/week12_manifest.json',
  'Data/processed/week12/week12_replay_inputs.csv', 'Reports/week11/tables/metrics.csv',
  'Reports/week12/tables/week12_replay_predictions.csv', 'requirements_week13.txt'
)
foreach ($path in $paths) { if (!(Test-Path -LiteralPath $path)) { throw "Missing: $path" } }
```

Expect the Laoshi88 airline forecasting remote and 12 archives. The notebook needs the repository checkout with its existing data and source modules. Close other memory-intensive sessions before fitting the two networks.

### 2. Check dependencies in the same kernel

In VS Code select the Python 3.12 interpreter used for Week 12 as both the notebook kernel and terminal interpreter. Open a new terminal after selecting it. Verify the path against the kernel shown in VS Code. The existing Windows manifest records scikit-learn 1.9.0. The Week 13 post-run notebook records Windows, Python 3.12.10 and scikit-learn 1.9.0.

```powershell
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install --dry-run -r .\requirements_week13.txt
```

If the dry run proposes missing or incompatible packages, apply the requirements to that interpreter, then restart the notebook kernel. If everything is satisfied, proceed directly to the notebook.

```powershell
python -m pip install -r .\requirements_week13.txt
python -m pip check
```

### 3. Execute the notebook

Open the [source notebook](../../Notebooks/week13/airline_forecasting_lifecycle.ipynb), select the verified kernel and use **Run All**. Wait for the final chart and monthly alert counts. Use **Save As** to save the executed copy in `Notebooks/week13/Executed` with the source filename. The clean source and completed output have separate locations.

For a terminal run with the selected Python executable, register a kernel pointing to that interpreter and execute the same notebook. This reuses your existing environment.

```powershell
python -m ipykernel install --user --name adan8888-w13 --display-name "ADAN8888 project"
$dir = '.\Notebooks\week13'
$name = 'airline_forecasting_lifecycle'
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=adan8888-w13 --ExecutePreprocessor.timeout=-1 --output-dir "$dir\Executed" "$dir\$name.ipynb"
if ($LASTEXITCODE -ne 0) { throw 'Notebook execution failed. Read the first error before continuing.' }
```

### 4. Review the completed run

Open the [executed PDF](../../Notebooks/week13/Executed/airline_forecasting_lifecycle.pdf). Cell 5 shows the mitigation decision, cell 7 shows all five forecasts and the zero replay difference, and cell 8 shows the chart and three yellow months. The supplied PDF already contains the executed cells. After a local rerun, open the executed copy and export it again. A browser-print alternative works without a TeX installation. Run from the repository root:

```powershell
$name = 'airline_forecasting_lifecycle'
$executed = ".\Notebooks\week13\Executed\$name.ipynb"
python -m nbconvert --to html --output-dir "$env:TEMP" $executed
if ($LASTEXITCODE -ne 0) { throw 'HTML export failed.' }
Start-Process "$env:TEMP\$name.html"
```

Use **Ctrl+P → Save as PDF**. Save to `Notebooks/week13/Executed/airline_forecasting_lifecycle.pdf`; turn browser headers and footers off and use preview to check long code lines, all output tables and the last chart. Inspect the saved PDF and the written report separately.

```powershell
Import-Csv .\Reports\week13\tables\validation.csv | Format-Table -AutoSize
Import-Csv .\Reports\week13\tables\history_groups.csv | Format-Table -AutoSize
Import-Csv .\Reports\week13\tables\monthly_monitor.csv | Group-Object Status
Import-Csv .\Reports\week13\tables\batch_forecasts.csv | Format-Table -AutoSize
```

The monitoring CSV has no red months, so PowerShell lists only green and yellow groups. Differences in last-place decimals are expected. If a local fresh fit changes the mitigation or selection conclusion, reconcile it with the frozen and archived results before changing the report. Confirm the written report and output PDF contain the performance values shown above.

The three yellow months were November 2024 (933.60 passengers), January 2025 (991.01) and November 2025 (978.18). The test-period subgroup counts sum to 264,291. The 21 monthly rows cover the same 264,291 forecasts.

## Interpretation safeguards

The historical test covers target months previously examined in the project. The five-row replay verifies scoring consistency. A prospective planning pilot requires independently timestamped inputs, issued forecasts, observed outcomes and a planning baseline available at issue time. See the report for the mitigation decision and escalation criteria.

## Repository

[Airline demand forecasting project](https://github.com/Laoshi88/ADAN8888-Airline-Demand-Forecasting)

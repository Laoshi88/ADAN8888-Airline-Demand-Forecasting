# ADAN8888 Applied Analytics Project — Airline Passenger Demand Forecasting

This project uses BTS T-100 Domestic Segment records to forecast next-month passenger demand by carrier and directional route. The weekly reports document the progression from data preparation to retrospective model evaluation.

| Week | Report and reproduction steps | Executed notebook and PDF |
| --- | --- | --- |
| 1 | [Problem and dataset](Reports/week01/README.md) | [Saved outputs](Notebooks/week01/Executed/) |
| 2 | [Dataset ingestion and exploration](Reports/week02/README.md) | [Saved outputs](Notebooks/week02/Executed/) |
| 3 | [Exploratory analysis and chronological split](Reports/week03/README.md) | [Saved outputs](Notebooks/week03/Executed/) |
| 4 | [Model-ready data](Reports/week04/README.md) | [Saved outputs](Notebooks/week04/Executed/) |
| 5 | [Feature engineering and PCA](Reports/week05/README.md) | [Saved outputs](Notebooks/week05/Executed/) |
| 6 | [Ridge regression](Reports/week06/README.md) | [Saved outputs](Notebooks/week06/Executed/) |
| 7 | [Histogram gradient boosting](Reports/week07/README.md) | [Saved outputs](Notebooks/week07/Executed/) |
| 8 | [Multilayer perceptron](Reports/week08/README.md) | [Saved outputs](Notebooks/week08/Executed/) |
| 9 | [Model selection and final evaluation](Reports/week09/README.md) | [Saved outputs](Notebooks/week09/Executed/) |
| 10 | [Demand-history refit](Reports/week10/README.md) | [Saved outputs](Notebooks/week10/Executed/) |
| 11 | [Forecast explanations and bias audit](Reports/week11/README.md) | [Saved outputs](Notebooks/week11/Executed/) |
| 12 | [Batch deployment and monitoring](Reports/week12/README.md) | [Saved outputs](Notebooks/week12/Executed/) |
| 13 | [End-to-end forecasting portfolio and Windows run guide](Reports/week13/README.md) | [Executed notebook and PDF](Notebooks/week13/Executed/) |

Run the weekly PowerShell examples from the repository root. Each weekly README identifies the source notebook, Python dependencies, and expected outputs.
___

**Unit of analysis:** `UniqueCarrier × Origin × Dest × Year-Month` after filtering to service class `F` and aggregating aircraft-level records.

**Target:** Passengers in month `t+1`.

## GitHub Repository

- GitHub profile: `Laoshi88`
- Repository name: `ADAN8888-Airline-Demand-Forecasting`
- Instructor collaborator: `savasnurtekin` (or `savasnu@bc.edu`)

## Repository Structure

The structure below follows the course's Git/GitHub instructions. The Cookiecutter `docs/` and `references/` folders are intentionally not used.

- `Data/`: all project datasets
  - `Data/raw/`: immutable BTS source downloads and source/download documentation
  - `Data/processed/`: cleaned, filtered, aggregated, and later model-ready datasets
- `Models/`: serialized model objects later in the semester
- `Notebooks/`: Jupyter notebooks
- `Reports/`: weekly written reports and supporting report artifacts
- `Src/`: Python source code
- `README.md`: project description and repository navigation
- `requirements.txt`: Python dependencies required to run the project

## File Naming Convention

Weekly artifacts follow the instructor's `week#_type_description` convention. Examples:

- `week1_data_t100_domestic_segment_all_carriers_2015.zip`
- `week1_notebook_environment_check.ipynb`
- `week1_report_identify_problem_statement_and_dataset.pdf`
- `week1_src_download_t100_domestic_segment.py`
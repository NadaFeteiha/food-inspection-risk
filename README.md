# Predicting Unsatisfactory Food Inspections in King County

Capstone project: rank King County food establishments by their risk of an **Unsatisfactory** result at their next routine inspection, so inspection managers can find more problems with the same number of visits.

**Guiding question:** with the same 100 visits, which ranking finds more Unsatisfactory establishments?

**Dashboard:** [https://nadafeteiha.streamlit.app/](https://nadafeteiha.streamlit.app/)

## BLUF

**With the same 100 inspection visits, the model finds 87 Unsatisfactory establishments. The past-failure rule finds 69, and random order finds 28.** Inspection managers can use its ranking to decide where to go first when they cannot visit everyone soon.

The result comes from 11,753 establishments in 2026, a year the model did not learn from. The ranking supports inspectors and does not replace their judgment.

## Results on the 2026 test

Each establishment is scored on 2026-01-01 using only earlier inspections (data through Dec 15, 2026). 28.2% were Unsatisfactory at their next routine inspection. All choices were frozen before the 2026 data was opened.

| Ranking | PR-AUC | Unsatisfactory rate in top 10% | Found in first 100 visits |
|---|---|---|---|
| Random order | 0.282 | 28.2% | 28 |
| Same result as last time | 0.412 | 51.6% | 51 |
| Past-failure rule | 0.512 | 67.0% | 69 |
| **Random forest (selected)** | **0.586** | **72.9%** | **87** |

* The model was chosen on the 2025 validation cohort (10,831 establishments), where random forest, gradient boosting and logistic regression were close (PR-AUC 0.556 to 0.560) and all beat the past-failure rule (0.484).
* On the same 2025 cohort, the past-failure rule's top 10% is 62.7% Unsatisfactory (the pitch's preliminary 66% was computed on all 2025 inspections, not one row per establishment).
* Establishments with no inspection history (1,304 in 2026) are where rules have nothing to use: the model's top 10% in that group was 38.2% Unsatisfactory against a 22.5% base rate.

Full details, charts and checks are in the notebook.

## Repository layout

```
data/
  raw/food_inspections_2026-12-16.csv.gz   King County export used in this project (113,803 violation rows)
  download_data.py                         downloads a fresh copy from King County Open Data
notebooks/
  food_inspection_risk.ipynb               full CRISP-DM workflow, executed with outputs
src/
  features.py                              cleaning, cohorts, and the HistoryFeatures pipeline step
tests/
  test_features.py                         hand-checked tests (multi-visit, no history, same-day records)
models/
  final_pipeline.joblib                    fitted Pipeline (history features + preprocessing + random forest)
dashboard/
  app.py, charts.py                        Streamlit dashboard with the 2026 results
  build_data.py                            prepares the summary files in dashboard/data/
reports/
  frozen_choices.json                      choices written before the 2026 test was opened
  results.json                             validation and test metrics
```

## Data usage guide

**Get the data.** The export used here is already in `data/raw/`, so nothing needs to be downloaded. Pandas reads the `.csv.gz` file directly. For newer records, run `python data/download_data.py`; it saves a new dated file and keeps the old one. The results above belong to the Dec 16, 2026 export, and newer data will give different numbers.

**What a row is.** Each row is one violation, not one inspection. An inspection with three violations has three rows, and an inspection with none has one row with empty violation columns. Use `inspection_serial_num` to count inspections.

| Column | Meaning | Use in this project |
|---|---|---|
| `business_id` | establishment ID | links inspections of the same place |
| `inspection_serial_num` | inspection ID | groups violation rows into one inspection |
| `inspection_date` | date of the visit | decides what counts as history |
| `inspection_type` | routine, return or educational | only routine visits can be the target |
| `inspection_result` | Satisfactory, Unsatisfactory and others | the target, and past results |
| `inspection_score` | violation points, higher is worse | past visits only |
| `inspection_closed_business` | whether the visit closed the business | past visits only |
| `violation_type`, `violation_description`, `violation_points` | RED or BLUE, code and text, points | past visits only |
| `classification`, `seating_range`, `risk_category`, `city`, `zip_code` | business profile | features |
| `name`, `address`, `parcel_number`, `program_identifier` | identity of the business | dropped on load |
| `grade` | county grade from recent scores | dropped, because it could leak the result |

**Load it in Python**, from the repository root:

```python
from src.features import load_raw, clean_rows, build_inspections

rows = clean_rows(load_raw("data/raw/food_inspections_2026-12-16.csv.gz"))  # one row per violation
inspections = build_inspections(rows)                                       # one row per inspection
```

**Use it with care.** The data is public and names real businesses. Do not publish a risk list with names, and do not read a result as proof of illness. The result and score of the inspection being predicted must never be used as features.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # history-feature tests
jupyter notebook notebooks/food_inspection_risk.ipynb   # Run All (about 4 minutes)
```

To score establishments with the saved pipeline, from the repository root:

```python
import joblib
import pandas as pd

model = joblib.load("models/final_pipeline.joblib")
to_score = pd.DataFrame({
    "business_id": ["new-place"],
    "scoring_date": [pd.Timestamp("2026-01-01")],
    "classification": ["General Food Services"],
    "seating_range": ["13-50"],
    "risk_category": ["3"],
    "city": ["SEATTLE"],
    "zip_code": ["98105"],
})
model.predict_proba(to_score)[:, 1]
```

The pipeline looks up each `business_id` in the inspections saved with it (before 2026). A place it does not know is scored as having no history. The score is for ranking and is not a calibrated probability. Load the file with the scikit-learn version in `requirements.txt`.

To run the dashboard on your computer:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

The dashboard reads the summary files in `dashboard/data/`. Run `python dashboard/build_data.py` to rebuild them from the raw data and the saved model.

## Method in short

* **Data:** King County Open Data, Food Establishment Inspection Data (dataset `r878-4sxa`), 2021 to 2026. Rows are violations, collapsed to one row per inspection. Names and addresses are dropped on load; grade is excluded (computed from recent scores).
* **Scoring date:** January 1 of each year. Features use only inspections dated before that day. The target is the result of the establishment's first routine inspection of the year. One row per establishment per year.
* **Splits by time:** 2022 to 2024 cohorts train (history from 2021), 2025 validates, 2026 tests once.
* **Features:** past routine visits, past Unsatisfactory count and share, last result and score, recent scores, red and blue violation points, the 10 most common violation codes, return and educational visits, closures, days since last visit, and business profile (type, seating, risk category, city, ZIP).
* **Pipeline:** `HistoryFeatures` (history features), then imputation, scaling and one-hot encoding, then the model. It is saved as one file.
* **Models:** same-as-last rule, past-failure rule, logistic regression, random forest, gradient boosting, each tuned as a full pipeline with randomized search on expanding time-ordered folds (2022 to 2023, 2022-2023 to 2024).
* **Leakage control:** the history step uses only inspections before each row's scoring date, with unit tests; hand checks on three real establishments (shown anonymously).

## Limits

The model supports inspectors and does not replace their judgment. It predicts inspection results, not illness. The 2026 cohort only includes establishments already inspected in 2026. No rankings of named businesses are published.

## Data source

King County. *Food Establishment Inspection Data*. King County Open Data. https://data.kingcounty.gov/d/r878-4sxa (export of Dec 16, 2026).

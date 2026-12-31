# Predicting Unsatisfactory Food Inspections in King County

Capstone project: rank King County food establishments by their risk of an **Unsatisfactory** result at their next routine inspection, so inspection managers can find more problems with the same number of visits.

**Guiding question:** with the same 100 visits, which ranking finds more Unsatisfactory establishments?

**Dashboard:** [https://nadafeteiha.streamlit.app/](https://nadafeteiha.streamlit.app/)

## MVP results (2026 test, run once after freezing choices)

Cohort: 11,753 establishments with a routine inspection in 2026 (data through Dec 15, 2026), scored on 2026-01-01 using only earlier inspections. 28.2% were Unsatisfactory at their next routine inspection.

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
  raw/food_inspections_2026-12-16.csv.gz   King County export used for the MVP (113,803 violation rows)
  download_data.py                         downloads a fresh copy from King County Open Data
notebooks/
  food_inspection_risk_mvp.ipynb           full CRISP-DM workflow, executed with outputs
src/
  features.py                              cleaning, one row per inspection, history features, cohorts
tests/
  test_features.py                         hand-checked tests (multi-visit, no history, same-day records)
models/
  final_pipeline.joblib                    fitted scikit-learn Pipeline (preprocessing + random forest)
dashboard/
  app.py, charts.py                        Streamlit dashboard with the 2026 results
  build_data.py                            prepares the summary files in dashboard/data/
reports/
  frozen_choices.json                      choices written before the 2026 test was opened
  results.json                             validation and test metrics
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # history-feature tests
jupyter notebook notebooks/food_inspection_risk_mvp.ipynb   # Run All (about 3 minutes)
```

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
* **Models:** same-as-last rule, past-failure rule, logistic regression, random forest, gradient boosting, in a scikit-learn `Pipeline`, tuned with randomized search on expanding time-ordered folds (2022 to 2023, 2022-2023 to 2024).
* **Leakage control:** a separate, tested history function; hand checks on three real establishments (shown anonymously).

## Limits

The model supports inspectors and does not replace their judgment. It predicts inspection results, not illness. The 2026 cohort only includes establishments already inspected in 2026. No rankings of named businesses are published.

## Data source

King County. *Food Establishment Inspection Data*. King County Open Data. https://data.kingcounty.gov/d/r878-4sxa (export of Dec 16, 2026).

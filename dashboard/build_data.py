"""Prepare the small summary files that the dashboard reads.

The saved pipeline scores the same 2026 test cohort as the notebook. Nothing is
trained or tuned here. The script stops if its numbers do not match
reports/results.json.

Run from the repository root:  python dashboard/build_data.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import (
    CATEGORICAL_FEATURES, PIPELINE_INPUTS, add_violation_codes, build_cohort, build_inspections, clean_rows, load_raw,
)

OUT = ROOT / "dashboard" / "data"
RAW_FILE = ROOT / "data/raw/food_inspections_2026-12-16.csv.gz"
MODEL_FILE = ROOT / "models/final_pipeline.joblib"
MAX_VISITS = 2000   # largest value of the dashboard slider
MIN_GROUP_SIZE = 100  # groups smaller than this are not shown


def expected_found(target: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Expected Unsatisfactory establishments found after 0, 1, ..., n visits.

    Visits follow the score from high to low. Establishments with the same
    score are visited in random order, so each one counts as its tie group's
    Unsatisfactory rate. This is the exact average over all tie-breaks.
    """
    df = pd.DataFrame({"target": target, "score": score}).sort_values("score", ascending=False)
    per_visit = df.groupby("score")["target"].transform("mean")
    return np.r_[0, per_visit.cumsum()]


def group_table(cohort: pd.DataFrame, column: str) -> pd.DataFrame:
    """Counts and rates for each group, using the model's top 10% list."""
    table = cohort.groupby(column).agg(
        establishments=("target", "size"),
        unsat_rate=("target", "mean"),
        in_top10=("in_top10", "sum"),
        found_in_top10=("found_in_top10", "sum"),
    )
    table = table[table["establishments"] >= MIN_GROUP_SIZE]
    return table.sort_values("establishments", ascending=False).rename_axis("group").reset_index()


def check_against_report(gains: pd.DataFrame, top10_rate: float, report: dict) -> None:
    """Stop if the dashboard numbers differ from the notebook's saved results."""
    test = report["test_2026"]
    at_100 = gains.set_index("visits").loc[100]
    # The notebook averaged 500 random tie-breaks, so the rule may differ slightly.
    pairs = [
        (at_100["model"], test["Random forest"]["Found in first 100"], 0.01),
        (at_100["past_failure_rule"], test["Past-failure rule"]["Found in first 100"], 0.5),
        (at_100["random_order"], test["Random"]["Found in first 100"], 0.01),
        (top10_rate, test["Random forest"]["Unsat rate in top 10%"], 0.0001),
    ]
    for ours, saved, tolerance in pairs:
        print(f"dashboard {ours:.4f}  notebook {saved:.4f}")
        if abs(ours - saved) > tolerance:
            raise ValueError(f"Dashboard number {ours} does not match the notebook ({saved})")


def main() -> None:
    frozen = json.loads((ROOT / "reports/frozen_choices.json").read_text())
    report = json.loads((ROOT / "reports/results.json").read_text())

    rows = clean_rows(load_raw(RAW_FILE))
    inspections = add_violation_codes(build_inspections(rows), rows, frozen["violation_codes"])
    cohort = build_cohort(inspections, "2026-01-01", "2027-01-01")

    model = joblib.load(MODEL_FILE)
    cohort = cohort.join(model["history"].transform(cohort[PIPELINE_INPUTS]).drop(columns=CATEGORICAL_FEATURES))
    cohort["score"] = model.predict_proba(cohort[PIPELINE_INPUTS])[:, 1]
    target = cohort["target"].to_numpy()

    # Establishments with no history get the 2022-2025 rate, as in the notebook.
    prior = pd.concat(
        [build_cohort(inspections, f"{y}-01-01", f"{y + 1}-01-01")["target"] for y in range(2022, 2026)]
    ).mean()

    # 1. Gains curves
    gains = pd.DataFrame({
        "visits": np.arange(len(cohort) + 1),
        "model": expected_found(target, cohort["score"].to_numpy()),
        "past_failure_rule": expected_found(target, cohort["past_unsat_share"].fillna(prior).to_numpy()),
        "random_order": np.arange(len(cohort) + 1) * target.mean(),
    })

    # 2. Groups, using the notebook's top 10% list
    n_top = int(np.ceil(0.10 * len(cohort)))
    cohort["city"] = cohort["city"].str.title().replace({"Seatac": "SeaTac"})
    cohort["in_top10"] = (cohort["score"].rank(method="first", ascending=False) <= n_top).astype(int)
    cohort["found_in_top10"] = cohort["in_top10"] * cohort["target"]
    check_against_report(gains, cohort["found_in_top10"].sum() / n_top, report)

    # 3. Five highest scores. No name, ID, city, date or inspection score is kept,
    #    because those could be matched to a business in the public county data.
    top = cohort.nlargest(5, "score")
    examples = pd.DataFrame({
        "example": [f"Establishment {i}" for i in range(1, 6)],
        "business_type": top["classification"].to_numpy(),
        "seats": top["seating_range"].to_numpy(),
        "past_unsat": top["n_prior_unsat"].astype(int).to_numpy(),
        "past_routine": top["n_prior_routine"].astype(int).to_numpy(),
        "result_2026": np.where(top["target"] == 1, "Unsatisfactory", "Satisfactory"),
    })

    OUT.mkdir(parents=True, exist_ok=True)
    gains[gains["visits"] <= MAX_VISITS].round(3).to_csv(OUT / "gains.csv", index=False)
    group_table(cohort, "city").to_csv(OUT / "by_city.csv", index=False)
    group_table(cohort, "classification").to_csv(OUT / "by_type.csv", index=False)
    examples.to_csv(OUT / "examples.csv", index=False)
    summary = {
        "establishments": len(cohort),
        "unsatisfactory": int(target.sum()),
        "top10_size": n_top,
        "top10_found": int(cohort["found_in_top10"].sum()),
        "data_through": str(inspections["inspection_date"].max().date()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()

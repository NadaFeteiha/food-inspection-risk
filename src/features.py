"""Data preparation and history features for the food inspection risk project.

The main rule: a feature for an establishment may only use inspections
dated strictly BEFORE the scoring date. The scoring date is the day the
inspection manager would see the ranking (January 1 of each year here).

Pipeline of functions:
    load_raw -> clean_rows -> build_inspections -> build_cohort
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_RESULTS = ("Satisfactory", "Unsatisfactory")

# Columns we drop on load: names and addresses identify businesses and are
# not needed for modelling. Grade is excluded because the county computes it
# from recent inspection scores (leakage risk).
DROP_COLUMNS = ["name", "address", "parcel_number", "program_identifier", "grade"]

NUMERIC_FEATURES = [
    "has_history",
    "n_prior_routine",
    "n_prior_unsat",
    "past_unsat_share",
    "last_result_unsat",
    "last_score",
    "mean_score_last3",
    "max_score",
    "mean_red_points",
    "mean_blue_points",
    "n_red_violations",
    "unsat_last_365d",
    "n_return_inspections",
    "n_educational_inspections",
    "n_closures",
    "days_since_last_visit",
    "days_since_last_routine",
    "days_since_first_seen",
]
CATEGORICAL_FEATURES = ["classification", "seating_range", "risk_category", "city", "zip_code"]


# ---------------------------------------------------------------------------
# 1. Load and clean
# ---------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    """Read the county export (one row per violation)."""
    return pd.read_csv(path, low_memory=False, dtype={"zip_code": str, "parcel_number": str})


def clean_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix types and labels at the violation-row level."""
    df = raw.drop(columns=[c for c in DROP_COLUMNS if c in raw.columns]).copy()
    df["inspection_date"] = pd.to_datetime(df["inspection_date"]).dt.normalize()
    df["city"] = df["city"].fillna("UNKNOWN").str.strip().str.upper()
    df["classification"] = (
        df["classification"].str.strip().replace({"General Food Service": "General Food Services"})
    )
    df["seating_range"] = df["seating_range"].fillna("Unknown")
    df["risk_category"] = df["risk_category"].map(
        lambda x: "Unknown" if pd.isna(x) else str(int(x))
    )
    df["zip_code"] = df["zip_code"].astype(str).str[:5]
    df["violation_code"] = df["violation_description"].str[:4]
    return df


# ---------------------------------------------------------------------------
# 2. One row per inspection
# ---------------------------------------------------------------------------
def build_inspections(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse violation rows so that each inspection appears once.

    Several violation rows of the same inspection add up to one inspection
    with counts and summed points.
    """
    rows = rows.copy()
    rows["is_red"] = (rows["violation_type"] == "RED").astype(int)
    rows["is_blue"] = (rows["violation_type"] == "BLUE").astype(int)
    rows["red_points"] = rows["violation_points"].where(rows["is_red"] == 1, 0)
    rows["blue_points"] = rows["violation_points"].where(rows["is_blue"] == 1, 0)

    agg = rows.groupby("inspection_serial_num").agg(
        business_id=("business_id", "first"),
        inspection_date=("inspection_date", "first"),
        inspection_type=("inspection_type", "first"),
        inspection_result=("inspection_result", "first"),
        inspection_score=("inspection_score", "first"),
        closed=("inspection_closed_business", lambda s: int((s == "Yes").any())),
        n_red=("is_red", "sum"),
        n_blue=("is_blue", "sum"),
        red_points=("red_points", "sum"),
        blue_points=("blue_points", "sum"),
        classification=("classification", "first"),
        seating_range=("seating_range", "first"),
        risk_category=("risk_category", "first"),
        city=("city", "first"),
        zip_code=("zip_code", "first"),
    )
    agg = agg.reset_index()
    agg["is_routine"] = agg["inspection_type"].str.startswith("Routine")
    agg["is_target_eligible"] = agg["is_routine"] & agg["inspection_result"].isin(TARGET_RESULTS)
    agg["unsat"] = (agg["inspection_result"] == "Unsatisfactory").astype(int)
    return agg.sort_values(["business_id", "inspection_date", "inspection_serial_num"]).reset_index(
        drop=True
    )


def violation_code_counts(rows: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Per inspection: 1 if the inspection cited each violation code."""
    sub = rows[rows["violation_code"].isin(codes)]
    tab = pd.crosstab(sub["inspection_serial_num"], sub["violation_code"]).clip(upper=1)
    tab = tab.reindex(columns=codes, fill_value=0)
    tab.columns = [f"viol_{c}" for c in codes]
    return tab


# ---------------------------------------------------------------------------
# 3. History features at a scoring date
# ---------------------------------------------------------------------------
def history_features(
    inspections: pd.DataFrame,
    scoring_date: str | pd.Timestamp,
    business_ids,
    code_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """History features for each business, using only inspections dated
    strictly before ``scoring_date``.

    Same-day records: when a business has two routine records on the same
    day we cannot verify their order, so the "last result" of that day is
    the worse of the two (Unsatisfactory if either is). Both still count as
    past history because the whole day is before the scoring date.
    """
    s = pd.Timestamp(scoring_date)
    ids = pd.Index(pd.unique(pd.Series(list(business_ids))), name="business_id")
    hist = inspections[(inspections["inspection_date"] < s) & inspections["business_id"].isin(ids)]

    out = pd.DataFrame(index=ids)
    by_all = hist.groupby("business_id")
    out["n_return_inspections"] = by_all["inspection_type"].apply(
        lambda t: (t == "Return Inspection").sum()
    )
    out["n_educational_inspections"] = by_all["inspection_type"].apply(
        lambda t: (t == "Educational Inspection").sum()
    )
    out["n_closures"] = by_all["closed"].sum()
    out["days_since_last_visit"] = (s - by_all["inspection_date"].max()).dt.days
    out["days_since_first_seen"] = (s - by_all["inspection_date"].min()).dt.days

    rt = hist[hist["is_target_eligible"]]
    by_rt = rt.groupby("business_id")
    out["n_prior_routine"] = by_rt.size()
    out["n_prior_unsat"] = by_rt["unsat"].sum()
    out["max_score"] = by_rt["inspection_score"].max()
    out["mean_red_points"] = by_rt["red_points"].mean()
    out["mean_blue_points"] = by_rt["blue_points"].mean()
    out["n_red_violations"] = by_rt["n_red"].sum()
    out["unsat_last_365d"] = rt[rt["inspection_date"] >= s - pd.Timedelta(days=365)].groupby(
        "business_id"
    )["unsat"].sum()
    out["days_since_last_routine"] = (s - by_rt["inspection_date"].max()).dt.days

    # Collapse same-day routine records into one visit (worst result, max score)
    days = rt.groupby(["business_id", "inspection_date"]).agg(
        unsat=("unsat", "max"), score=("inspection_score", "max")
    )
    days = days.reset_index().sort_values(["business_id", "inspection_date"])
    last = days.groupby("business_id").tail(1).set_index("business_id")
    out["last_result_unsat"] = last["unsat"]
    out["last_score"] = last["score"]
    out["mean_score_last3"] = days.groupby("business_id").tail(3).groupby("business_id")["score"].mean()

    if code_table is not None:
        ct = code_table.reindex(rt["inspection_serial_num"]).fillna(0)
        ct.index = rt["business_id"].values
        ct = ct.groupby(level=0).sum()
        for c in code_table.columns:
            out[c] = ct[c] if len(ct) else np.nan

    # Counts are 0 (not missing) for businesses without history
    count_cols = [
        "n_prior_routine", "n_prior_unsat", "n_red_violations", "unsat_last_365d",
        "n_return_inspections", "n_educational_inspections", "n_closures",
    ] + ([c for c in code_table.columns] if code_table is not None else [])
    out[count_cols] = out[count_cols].fillna(0)
    out["has_history"] = (out["n_prior_routine"] > 0).astype(int)
    out["past_unsat_share"] = out["n_prior_unsat"] / out["n_prior_routine"].replace(0, np.nan)
    return out


# ---------------------------------------------------------------------------
# 4. Cohort: one row per establishment for a scoring date
# ---------------------------------------------------------------------------
def build_cohort(
    inspections: pd.DataFrame,
    scoring_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    code_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per establishment whose next routine inspection (with a
    Satisfactory/Unsatisfactory result) falls in [scoring_date, end_date).

    target = 1 if that next routine visit was Unsatisfactory. If two routine
    records share that first day, the visit counts as Unsatisfactory when
    either record is. Profile columns (type, seating, risk category,
    location) are registration attributes taken from that visit's record.
    """
    s, e = pd.Timestamp(scoring_date), pd.Timestamp(end_date)
    window = inspections[
        inspections["is_target_eligible"]
        & (inspections["inspection_date"] >= s)
        & (inspections["inspection_date"] < e)
    ]
    first_day = window.groupby("business_id")["inspection_date"].transform("min")
    nxt = window[window["inspection_date"] == first_day]
    target = nxt.groupby("business_id").agg(
        target=("unsat", "max"),
        visit_date=("inspection_date", "first"),
        n_records_that_day=("inspection_serial_num", "size"),
        **{c: (c, "first") for c in CATEGORICAL_FEATURES},
    )
    feats = history_features(inspections, s, target.index, code_table)
    cohort = target.join(feats)
    cohort.insert(0, "scoring_date", s)
    return cohort.reset_index()

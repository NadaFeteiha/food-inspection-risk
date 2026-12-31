"""Data preparation and history features for the food inspection risk project.

The main rule: a feature for an establishment may only use inspections
dated strictly BEFORE the scoring date. The scoring date is the day the
inspection manager would see the ranking (January 1 of each year here).

Steps:
    load_raw -> clean_rows -> build_inspections -> build_cohort

``build_cohort`` gives the rows to rank and their targets. ``HistoryFeatures``
is the first step of the scikit-learn Pipeline and turns those rows into
model features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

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
PIPELINE_INPUTS = ["business_id", "scoring_date"] + CATEGORICAL_FEATURES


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


def add_violation_codes(
    inspections: pd.DataFrame, rows: pd.DataFrame, codes: list[str]
) -> pd.DataFrame:
    """Add one 0/1 column per violation code: was it cited in the inspection?"""
    cited = rows[rows["violation_code"].isin(codes)]
    table = pd.crosstab(cited["inspection_serial_num"], cited["violation_code"]).clip(upper=1)
    table = table.reindex(columns=codes, fill_value=0).add_prefix("viol_")
    out = inspections.join(table, on="inspection_serial_num")
    out[table.columns] = out[table.columns].fillna(0).astype(int)
    return out


def violation_columns(inspections: pd.DataFrame) -> list[str]:
    """Names of the violation-code columns added by ``add_violation_codes``."""
    return [c for c in inspections.columns if c.startswith("viol_")]


# ---------------------------------------------------------------------------
# 3. History features at a scoring date
# ---------------------------------------------------------------------------
def history_features(
    inspections: pd.DataFrame,
    scoring_date: str | pd.Timestamp,
    business_ids,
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
    types = hist.groupby(["inspection_type", "business_id"]).size()
    for column, kind in [
        ("n_return_inspections", "Return Inspection"),
        ("n_educational_inspections", "Educational Inspection"),
    ]:
        out[column] = types[types.index.get_level_values(0) == kind].droplevel(0)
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

    codes = violation_columns(inspections)
    if codes:
        out = out.join(by_rt[codes].sum())

    # Counts are 0 (not missing) for businesses without history
    count_cols = [
        "n_prior_routine", "n_prior_unsat", "n_red_violations", "unsat_last_365d",
        "n_return_inspections", "n_educational_inspections", "n_closures",
    ] + codes
    out[count_cols] = out[count_cols].fillna(0)
    out["has_history"] = (out["n_prior_routine"] > 0).astype(int)
    out["past_unsat_share"] = out["n_prior_unsat"] / out["n_prior_routine"].replace(0, np.nan)
    return out


class HistoryFeatures(TransformerMixin, BaseEstimator):
    """Pipeline step that builds the history features for each row.

    The input has one row per establishment and scoring date, with the columns
    in ``PIPELINE_INPUTS``. Each row only uses inspections dated before its own
    scoring date, so cross-validation folds cannot see later results.

    Parameters
    ----------
    inspections : DataFrame
        One row per inspection (``build_inspections``). It is saved with the
        pipeline. To score a later date, pass newer records with
        ``pipeline.set_params(history__inspections=...)``.
    """

    def __init__(self, inspections: pd.DataFrame):
        self.inspections = inspections

    def fit(self, X: pd.DataFrame, y=None) -> "HistoryFeatures":
        """Set the output columns. Nothing is learned from the target."""
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.numeric_ = NUMERIC_FEATURES + violation_columns(self.inspections)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the history and profile features, in the same row order as X."""
        check_is_fitted(self)
        parts = []
        for date, group in X.groupby("scoring_date"):
            history = history_features(self.inspections, date, group["business_id"])
            part = history.reindex(group["business_id"])[self.numeric_]
            parts.append(part.set_axis(group.index))
        return pd.concat(parts).loc[X.index].join(X[CATEGORICAL_FEATURES])

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Names of the output columns."""
        check_is_fitted(self)
        return np.asarray(self.numeric_ + CATEGORICAL_FEATURES, dtype=object)


# ---------------------------------------------------------------------------
# 4. Cohort: one row per establishment for a scoring date
# ---------------------------------------------------------------------------
def build_cohort(
    inspections: pd.DataFrame,
    scoring_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """One row per establishment whose next routine inspection (with a
    Satisfactory/Unsatisfactory result) falls in [scoring_date, end_date).

    target = 1 if that next routine visit was Unsatisfactory. If two routine
    records share that first day, the visit counts as Unsatisfactory when
    either record is. Profile columns (type, seating, risk category,
    location) are registration attributes taken from that visit's record.
    History features are not here: ``HistoryFeatures`` builds them.
    """
    s, e = pd.Timestamp(scoring_date), pd.Timestamp(end_date)
    window = inspections[
        inspections["is_target_eligible"]
        & (inspections["inspection_date"] >= s)
        & (inspections["inspection_date"] < e)
    ]
    first_day = window.groupby("business_id")["inspection_date"].transform("min")
    nxt = window[window["inspection_date"] == first_day]
    cohort = nxt.groupby("business_id").agg(
        target=("unsat", "max"),
        visit_date=("inspection_date", "first"),
        n_records_that_day=("inspection_serial_num", "size"),
        **{c: (c, "first") for c in CATEGORICAL_FEATURES},
    )
    cohort.insert(0, "scoring_date", s)
    return cohort.reset_index()

"""Hand-checked tests for the history features (run: pytest -q)."""
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (  # noqa: E402
    PIPELINE_INPUTS, HistoryFeatures, add_violation_codes, build_cohort, build_inspections, clean_rows,
)


def _row(biz, serial, date, result, score, vtype=None, points=0, itype="Routine Inspection/Field Review"):
    return dict(
        name="x", program_identifier=None, address="x", parcel_number="x", grade="x",
        business_id=biz, inspection_serial_num=serial, inspection_date=date,
        inspection_type=itype, inspection_result=result, inspection_score=score,
        inspection_closed_business="No", classification="General Food Services",
        seating_range=None, risk_category=3.0, city="Seattle", zip_code="98105",
        violation_type=vtype, violation_description=None if vtype is None else "2110 - cold holding",
        violation_points=points,
    )


def _inspections():
    rows = [
        # A: several prior visits; the 2024-03 visit has two violation rows
        _row("A", "A1", "2023-05-01", "Satisfactory", 0),
        _row("A", "A2", "2024-03-01", "Unsatisfactory", 35, "RED", 25),
        _row("A", "A2", "2024-03-01", "Unsatisfactory", 35, "BLUE", 10),
        _row("A", "A3", "2024-09-01", "Satisfactory", 5, "BLUE", 5),
        _row("A", "A4", "2025-02-01", "Unsatisfactory", 60, "RED", 60),  # target, must not leak
        # B: first ever inspection in 2025 -> no history
        _row("B", "B1", "2025-04-01", "Satisfactory", 0),
        # C: two routine records on the same day in 2024 (order unknown)
        _row("C", "C1", "2024-06-10", "Satisfactory", 0),
        _row("C", "C2", "2024-06-10", "Unsatisfactory", 40, "RED", 40),
        _row("C", "C3", "2025-01-15", "Satisfactory", 0),
    ]
    clean = clean_rows(pd.DataFrame(rows))
    return add_violation_codes(build_inspections(clean), clean, ["2110"])


def _data():
    insp = _inspections()
    cohort = build_cohort(insp, "2025-01-01", "2026-01-01")
    features = HistoryFeatures(insp).fit_transform(cohort[PIPELINE_INPUTS])
    return cohort[["business_id", "target"]].join(features).set_index("business_id")


def test_multi_visit_business():
    a = _data().loc["A"]
    assert a["n_prior_routine"] == 3          # A2's two violation rows count once
    assert a["n_prior_unsat"] == 1
    assert a["last_result_unsat"] == 0
    assert a["last_score"] == 5
    assert a["max_score"] == 35               # target score 60 is not used
    assert a["n_red_violations"] == 1
    assert a["viol_2110"] == 2                # cited in A2 and A3; the target A4 is not used
    assert a["days_since_last_routine"] == (pd.Timestamp("2025-01-01") - pd.Timestamp("2024-09-01")).days
    assert a["target"] == 1


def test_no_history_business():
    b = _data().loc["B"]
    assert b["has_history"] == 0
    assert b["n_prior_routine"] == 0
    assert pd.isna(b["past_unsat_share"]) and pd.isna(b["last_result_unsat"])
    assert b["target"] == 0


def test_same_day_records():
    c = _data().loc["C"]
    assert c["n_prior_routine"] == 2
    assert c["last_result_unsat"] == 1        # worst of the two same-day records
    assert c["target"] == 0


def test_transformer_ignores_records_from_the_scoring_date_on():
    insp = _inspections()
    X = build_cohort(insp, "2025-01-01", "2026-01-01")[PIPELINE_INPUTS]
    past_only = insp[insp["inspection_date"] < "2025-01-01"]
    pd.testing.assert_frame_equal(
        HistoryFeatures(insp).fit_transform(X), HistoryFeatures(past_only).fit_transform(X)
    )


def test_transformer_uses_each_rows_own_scoring_date_and_keeps_order():
    insp = _inspections()
    X = build_cohort(insp, "2025-01-01", "2026-01-01").query("business_id == 'A'")[PIPELINE_INPUTS]
    X = pd.concat([X, X.assign(scoring_date=pd.Timestamp("2024-01-01"))], ignore_index=True)
    step = pickle.loads(pickle.dumps(HistoryFeatures(insp).fit(X)))
    assert step.transform(X)["n_prior_routine"].tolist() == [3, 1]
    assert step.transform(X[::-1])["n_prior_routine"].tolist() == [1, 3]

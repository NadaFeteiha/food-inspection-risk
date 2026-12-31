"""Streamlit dashboard: food inspection risk ranking for King County.

Run from the repository root:  streamlit run dashboard/app.py
The data files come from dashboard/build_data.py.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from charts import MIN_LISTED, gains_chart, group_chart, group_table

DATA = Path(__file__).parent / "data"


@st.cache_data
def load_data():
    """Read the summary files prepared by build_data.py."""
    tables = {name: pd.read_csv(DATA / f"{name}.csv") for name in ["gains", "by_city", "by_type", "examples"]}
    return tables, json.loads((DATA / "summary.json").read_text())


tables, summary = load_data()
gains = tables["gains"]

st.set_page_config(page_title="Food inspection risk", layout="wide")
st.title("Which food establishments should we inspect first?")
st.write(
    "The model ranks King County food establishments by the risk of an **Unsatisfactory** result at their "
    f"next routine inspection. These are its results on **{summary['establishments']:,} establishments** "
    "inspected in 2026, a year the model did not learn from."
)

# --- 1. Gains chart and visits slider --------------------------------------
st.header("More problems found with the same visits")
chart_column, number_column = st.columns([2, 1], gap="large")
with number_column:
    visits = st.slider("Number of inspection visits", min_value=50, max_value=2000, value=100, step=50)
    row = gains.set_index("visits").loc[visits]
    model_found = round(row["model"])
    rule_found = round(row["past_failure_rule"])
    st.metric("Extra found by the model", f"{model_found - rule_found:+,}")
    left, right = st.columns(2)
    left.metric("Model finds", f"{model_found:,}")
    right.metric("Past-failure rule finds", f"{rule_found:,}")
    st.caption(
        "Extra is compared with the past-failure rule, which ranks establishments by the share of their past "
        "routine inspections that were Unsatisfactory. "
        f"Visiting in random order would find about {round(row['random_order']):,}."
    )
with chart_column:
    st.altair_chart(gains_chart(gains, visits), width="stretch")

# --- 2. Groups --------------------------------------------------------------
st.header("Results by area and business type")
st.write(
    f"The model's list is the {summary['top10_size']:,} establishments (10%) with the highest risk. "
    f"{summary['top10_found']:,} of them were Unsatisfactory."
)
for tab, name, label in zip(st.tabs(["Area", "Business type"]), ["by_city", "by_type"], ["Area", "Business type"]):
    with tab:
        left, right = st.columns(2, gap="large")
        left.altair_chart(group_chart(tables[name]), width="stretch")
        right.dataframe(group_table(tables[name], label), hide_index=True, width="stretch", height="content")
        right.caption(
            "Unsat. means Unsatisfactory in 2026, and the list is the model's top 10%. "
            f"Groups with fewer than 100 establishments are not shown. The chart leaves out groups with "
            f"fewer than {MIN_LISTED} establishments on the list, because their rate is not reliable."
        )

# --- 3. Examples --------------------------------------------------------------
st.header("The five highest-risk establishments")
examples = tables["examples"]
st.table(pd.DataFrame({
    "Example": examples["example"],
    "Business type": examples["business_type"],
    "Seats": examples["seats"],
    "Past routine inspections": [
        f"{u} of {n} Unsatisfactory" for u, n in zip(examples["past_unsat"], examples["past_routine"])
    ],
    "Result in 2026": examples["result_2026"],
}).set_index("Example"))
missed = 100 - round(gains.set_index("visits").loc[100, "model"])
st.caption(
    "Names and locations are left out on purpose. The model is not always right: "
    f"{missed} of the first 100 establishments on its list were Satisfactory."
)

# --- 4. Limits ----------------------------------------------------------------
st.header("How to read these results")
st.markdown(
    f"""
- The model supports inspectors. It does not replace their judgment.
- It predicts inspection results, not illness.
- Results come from one test year, with data through {summary['data_through']}. Another year may differ.
- Only establishments with a routine inspection in 2026 are included.
- The model works less well for establishments with no past inspections.
"""
)
st.caption("Source: King County Open Data, Food Establishment Inspection Data (r878-4sxa).")

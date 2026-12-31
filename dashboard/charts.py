"""Charts for the dashboard. Each function takes a table and returns an Altair chart."""
import altair as alt
import pandas as pd

RANKING_LABELS = {
    "model": "Model",
    "past_failure_rule": "Past-failure rule",
    "random_order": "Random",
}
RANKING_COLORS = ["#257de0", "#f47230", "#8a8a8a"]
LIST_LABEL = "On the model's top 10% list"
ALL_LABEL = "All establishments in the group"
MIN_LISTED = 10  # groups with fewer listed establishments have no reliable rate


def gains_chart(gains: pd.DataFrame, visits: int) -> alt.LayerChart:
    """Establishments found against visits made, with a marker at the chosen visits."""
    # Every 10th visit is enough to draw the lines and keeps the page light.
    wide = gains[gains["visits"] % 10 == 0].rename(columns=RANKING_LABELS)
    names = list(RANKING_LABELS.values())
    long = wide.melt("visits", value_vars=names, var_name="Ranking", value_name="found")

    chosen = alt.param(name="chosen_visits", value=visits)
    hover = alt.selection_point(name="hover", fields=["visits"], nearest=True, on="pointerover",
                                empty=False, clear="pointerout")
    x = alt.X("visits:Q", title="Inspection visits", scale=alt.Scale(domain=[0, 2000]),
              axis=alt.Axis(grid=False, tickCount=5))
    y = alt.Y("found:Q", title="Unsatisfactory establishments found")
    color = alt.Color("Ranking:N", scale=alt.Scale(domain=names, range=RANKING_COLORS),
                      legend=alt.Legend(orient="top", title=None, symbolType="stroke"))

    base = alt.Chart(long).encode(x=x)
    lines = base.mark_line(strokeWidth=2).encode(y=y, color=color)
    chosen_rule = base.mark_rule(color="#666666", strokeDash=[4, 4]).encode().transform_filter(
        (alt.datum.visits == chosen) & (alt.datum.Ranking == names[0]))
    chosen_points = base.mark_circle(size=90, stroke="white", strokeWidth=2, opacity=1).encode(
        y=y, color=color).transform_filter(alt.datum.visits == chosen)
    hover_rule = alt.Chart(wide).mark_rule(color="#bbbbbb").encode(
        x=x,
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("visits:Q", title="Visits", format=",")]
        + [alt.Tooltip(f"{n}:Q", title=f"{n} found", format=",.0f") for n in names],
    ).add_params(hover)
    return (lines + chosen_rule + chosen_points + hover_rule).add_params(chosen).properties(height=400)


def group_chart(groups: pd.DataFrame) -> alt.Chart:
    """Unsatisfactory rate on the model's list and in the whole group."""
    shown = groups[groups["in_top10"] >= MIN_LISTED].copy()
    shown[LIST_LABEL] = shown["found_in_top10"] / shown["in_top10"]
    shown[ALL_LABEL] = shown["unsat_rate"]
    shown["label"] = [f"{g} (n={n:,})" for g, n in zip(shown["group"], shown["establishments"])]
    long = shown.melt(["label", "establishments", "in_top10"], value_vars=[LIST_LABEL, ALL_LABEL],
                      var_name="Set", value_name="rate")
    series = [LIST_LABEL, ALL_LABEL]
    return alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", title=None, sort=list(shown["label"]), axis=alt.Axis(labelLimit=260)),
        yOffset=alt.YOffset("Set:N", sort=series),
        x=alt.X("rate:Q", title="Share Unsatisfactory in 2026", axis=alt.Axis(format="%", tickCount=5),
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Set:N", scale=alt.Scale(domain=series, range=["#257de0", "#b5b5b5"]),
                        legend=alt.Legend(orient="top", title=None, direction="vertical", labelLimit=300)),
        tooltip=[alt.Tooltip("label:N", title="Group"), alt.Tooltip("Set:N", title="Shown"),
                 alt.Tooltip("rate:Q", title="Unsatisfactory", format=".0%"),
                 alt.Tooltip("in_top10:Q", title="On the list", format=",")],
    ).properties(height=alt.Step(13))


def group_table(groups: pd.DataFrame, group_name: str) -> pd.DataFrame:
    """Readable table of counts for each group."""
    return pd.DataFrame({
        group_name: groups["group"],
        "Establishments": groups["establishments"],
        "Unsat. rate": (100 * groups["unsat_rate"]).round().astype(int).astype(str) + "%",
        "On list": groups["in_top10"],
        "Unsat. on list": groups["found_in_top10"],
    })

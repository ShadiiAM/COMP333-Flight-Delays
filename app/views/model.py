"""Model: how well the classifier works and what weather adds."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ACCENT_SOFT, NEUTRAL, accent, chart, evaluation, mode, style

MAIN = "LightGBM (schedule + weather)"
SCHED = "LightGBM (schedule only)"

ev = evaluation()
if ev is None:
    st.error("No evaluation results yet. Run `uv run python scripts/train_model.py`, then reload this page.",
             icon=":material/error:")
    st.stop()

st.title("How good is the model?")
st.caption("LightGBM trained on 2018 and 2019 flights, tested on July to December 2021 flights it never saw.")

results = pd.DataFrame(ev["metrics"])
test = results[results["split"] == "test"].set_index("model")
main = test.loc[MAIN]
m1, m2, m3, m4 = st.columns(4)
m1.metric("ROC-AUC", f"{main['roc_auc']:.3f}", help="0.5 is guessing, 1.0 is perfect ranking.")
m2.metric("PR-AUC", f"{main['pr_auc']:.3f}", delta=f"{main['pr_auc'] - main['prevalence']:+.3f} vs guessing",
          help="Precision-recall area; guessing scores the share of delayed flights.")
m3.metric("F1, delayed flights", f"{main['f1']:.3f}", help=f"At the decision threshold {ev['threshold']:.2f}.")
m4.metric("Brier score", f"{main['brier']:.3f}", help="Mean squared error of the probabilities; lower is better.")

st.subheader("What weather adds")
abl = pd.DataFrame(ev["ablation"])
labels = ["All test flights", "Bad-weather days", "Other days"]
fig = go.Figure([
    go.Bar(name="Schedule only", x=labels, y=abl["schedule_only_roc_auc"], marker_color=NEUTRAL[mode()],
           hovertemplate="%{x}<br>ROC-AUC %{y:.3f}<extra>Schedule only</extra>"),
    go.Bar(name="Schedule + weather", x=labels, y=abl["with_weather_roc_auc"], marker_color=accent(),
           hovertemplate="%{x}<br>ROC-AUC %{y:.3f}<extra>Schedule + weather</extra>"),
])
low = float(abl["schedule_only_roc_auc"].min())
fig.update_yaxes(range=[max(0.5, low - 0.05), min(1.0, float(abl["with_weather_roc_auc"].max()) + 0.03)])
chart(style(fig, height=300))
gain_all, gain_bad = abl["gain_roc_auc"].iloc[0], abl["gain_roc_auc"].iloc[1]
st.caption(f"Adding weather changes ROC-AUC by {gain_all:+.3f} on all test flights and by {gain_bad:+.3f} on "
           "bad-weather days (10 mm or more of precipitation, or snow on the ground).")

st.subheader("Model comparison")
table_view = test[["roc_auc", "pr_auc", "precision", "recall", "f1", "brier"]].rename(columns={
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "brier": "Brier"})
st.dataframe(table_view.style.format("{:.3f}"), width="stretch")

left, right = st.columns(2, gap="large")
curve_style = {MAIN: accent(), SCHED: ACCENT_SOFT[mode()], "Logistic regression": NEUTRAL[mode()]}
with left:
    fig = go.Figure()
    for name, colour in curve_style.items():
        c = ev["curves"].get(name)
        if c:
            fig.add_scatter(x=c["fpr"], y=c["tpr"], name=name, line=dict(color=colour, width=2.5 if name == MAIN else 1.5))
    fig.add_scatter(x=[0, 1], y=[0, 1], showlegend=False, line=dict(color="rgba(127,127,127,0.5)", dash="dot"))
    chart(style(fig, 340, "ROC curve"))
with right:
    fig = go.Figure()
    for name, colour in curve_style.items():
        c = ev["curves"].get(name)
        if c:
            fig.add_scatter(x=c["recall"], y=c["precision"], name=name,
                            line=dict(color=colour, width=2.5 if name == MAIN else 1.5))
    chart(style(fig, 340, "Precision and recall"))

left, right = st.columns(2, gap="large")
with left:
    cal = ev["calibration"]
    fig = go.Figure([go.Scatter(x=[0, 0.8], y=[0, 0.8], showlegend=False,
                                line=dict(color="rgba(127,127,127,0.5)", dash="dot")),
                     go.Scatter(x=cal["predicted"], y=cal["observed"], mode="lines+markers", showlegend=False,
                                line=dict(color=accent(), width=2.5),
                                hovertemplate="predicted %{x:.1%}<br>observed %{y:.1%}<extra></extra>")])
    fig.update_xaxes(tickformat=".0%"); fig.update_yaxes(tickformat=".0%")
    chart(style(fig, 320, "Calibration: predicted vs observed delay rate"))
with right:
    imp = pd.Series(ev["importance"]).sort_values()
    weather = set(ev["weather_factors"])
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h",
                           marker_color=[accent() if f in weather else NEUTRAL[mode()] for f in imp.index],
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(showticklabels=False)
    chart(style(fig, 320, "What drives the predictions (weather in orange)"))

with st.expander("Results by departure airport"):
    airports = pd.DataFrame(ev["per_airport"]).rename(columns={
        "origin_airport": "Airport", "flights": "Test flights", "pct_delayed": "Delayed", "roc_auc": "ROC-AUC"})
    st.dataframe(airports.style.format({"Test flights": "{:,}", "Delayed": "{:.1%}", "ROC-AUC": "{:.3f}"}),
                 hide_index=True, width="stretch")

st.subheader("Limitations")
st.markdown(
    "- Weather is daily, so a day's totals include hours after the flight left. In real use the values would "
    "come from a forecast.\n"
    "- Most delays have operational causes (late aircraft, airline, air traffic) that are not in the data.\n"
    "- 2020 (COVID-19) is atypical and is evaluated separately.\n"
    "- Destination weather is only known when the destination is one of the 18 departure airports.")

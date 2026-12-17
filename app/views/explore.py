"""Explore: how often flights are delayed under different weather and at different times."""

import plotly.graph_objects as go
import streamlit as st

from common import accent, airport_label, chart, scoped_airports, style, table

CONDITIONS = {"Precipitation": "precipitation", "Snow": "snow", "Wind": "wind", "Night temperature": "temperature"}

st.title("Delays and weather")
st.caption("Share of flights arriving 15 or more minutes late, 2018 to 2021, by conditions at the departure airport.")

agg = table("aggregates")
code = st.selectbox("Departure airport", ["ALL"] + scoped_airports(),
                    format_func=lambda c: "All 18 airports" if c == "ALL" else airport_label(c))
data = agg[agg["iata_code"] == code].assign(rate=lambda d: d["delayed"] / d["flights"])
if data.empty:
    st.info("No flights for this airport.", icon=":material/info:")
    st.stop()

years = data[data["dimension"] == "year"]
flights, overall = int(years["flights"].sum()), years["delayed"].sum() / years["flights"].sum()
heavy = data[(data["dimension"] == "precipitation") & (data["bucket_order"] == 4)]
m1, m2, m3 = st.columns(3)
m1.metric("Flights", f"{flights:,}")
m2.metric("Arrived 15+ minutes late", f"{overall:.1%}")
if not heavy.empty:
    m3.metric("On days with heavy precipitation", f"{heavy['rate'].iloc[0]:.1%}",
              delta=f"{100 * (heavy['rate'].iloc[0] - overall):+.1f} pts", delta_color="inverse")


def rate_bars(dim: str, height: int = 320, title: str | None = None) -> go.Figure:
    d = data[data["dimension"] == dim].sort_values("bucket_order")
    fig = go.Figure(go.Bar(x=d["bucket"], y=d["rate"], marker_color=accent(), customdata=d["flights"],
                           hovertemplate="%{x}<br>%{y:.1%} delayed<br>%{customdata:,} flights<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dot", line_color="rgba(127,127,127,0.7)",
                  annotation_text=f"all days {overall:.1%}", annotation_position="top left")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return style(fig, height, title)


choice = st.segmented_control("Weather condition", list(CONDITIONS), default="Precipitation")
chart(rate_bars(CONDITIONS[choice or "Precipitation"], height=360))

left, right = st.columns(2, gap="large")
with left:
    month = rate_bars("month", 280, "By month")
    month.update_xaxes(tickvals=[str(m) for m in range(1, 13)],
                       ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    chart(month)
with right:
    chart(rate_bars("hour", 280, "By scheduled departure hour"))
st.caption("Bars show the share of completed flights that arrived 15 or more minutes late. "
           "Cancelled and diverted flights are not included.")

"""Predict: delay probability for one flight, with the factors behind it."""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import NEUTRAL, accent, airport_label, chart, load_model, mode, scoped_airports, style, table
from flightdelay.features import build_feature_row

WEATHER_COLS = ["tmax_c", "tmin_c", "tavg_c", "prcp_mm", "snow_depth_mm", "wind_speed_kmh", "pressure_hpa"]


def clamp(value: float, lo: float, hi: float) -> float:
    return float(min(max(value, lo), hi))


def day_weather(code: str, day: dt.date) -> pd.Series | None:
    w = table("weather_daily")
    rows = w[(w["iata_code"] == code) & (w["date"] == pd.Timestamp(day))]
    return rows.iloc[0] if len(rows) else None


def month_average(code: str, month: int) -> pd.Series:
    w = table("weather_daily")
    return w[(w["iata_code"] == code) & (w["date"].dt.month == month)][WEATHER_COLS].mean()


st.title("Will this flight be delayed?")
st.caption("The chance of arriving 15 minutes or more late, estimated from the schedule and the day's weather.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The trained model is missing. Run `uv run python scripts/train_model.py`, then reload this page.",
             icon=":material/error:")
    st.stop()

routes = table("routes")
airline_names = table("airlines").set_index("airline_code")["airline_name"]
in_scope = set(scoped_airports())

inputs, result = st.columns([5, 7], gap="large")

with inputs:
    st.subheader("Flight")
    origins = scoped_airports()
    origin = st.selectbox("Departure airport", origins, index=origins.index("DEN"), format_func=airport_label)
    from_origin = routes[routes["origin_airport"] == origin]
    dests = from_origin.groupby("dest_airport")["flights"].sum().sort_values(ascending=False).index.tolist()
    dest = st.selectbox("Destination", dests, format_func=airport_label)
    route = from_origin[from_origin["dest_airport"] == dest].sort_values("flights", ascending=False)
    if route.empty:
        st.info("No airline flew this route between 2018 and 2021. Pick another destination.",
                icon=":material/info:")
        st.stop()
    airline = st.selectbox("Airline", route["airline_code"].tolist(),
                           format_func=lambda c: str(airline_names.get(c, c)))
    left, right = st.columns(2)
    flight_date = left.date_input("Date", value=dt.date(2019, 11, 26), min_value=dt.date(2018, 1, 1),
                                  max_value=dt.date(2030, 12, 31), format="YYYY-MM-DD")
    dep_hour = right.selectbox("Departure time", list(range(24)), index=17, format_func=lambda h: f"{h:02d}:00")

    st.subheader("Weather at departure")
    recorded = day_weather(origin, flight_date)
    base = recorded if recorded is not None else month_average(origin, flight_date.month)
    if recorded is not None:
        st.caption(f"Recorded at {origin} on {flight_date:%B %d, %Y}. Change any value to test a scenario.")
    else:
        st.caption(f"No recorded weather for this date. Values start at the {flight_date:%B} average for "
                   f"{origin}; change them to test a scenario.")
    key = f"{origin}-{flight_date}"
    prcp = st.slider("Precipitation (mm)", 0.0, 120.0, clamp(round(base["prcp_mm"], 1), 0, 120), 0.5, key=f"p{key}")
    snow = st.slider("Snow on the ground (mm)", 0, 400, int(clamp(base["snow_depth_mm"], 0, 400)), 10, key=f"s{key}")
    wind = st.slider("Average wind (km/h)", 0.0, 60.0, clamp(round(base["wind_speed_kmh"], 1), 0, 60), 0.5,
                     key=f"w{key}")
    tmin, tmax = st.slider("Temperature range (°C)", -30.0, 45.0,
                           (clamp(round(base["tmin_c"], 1), -30, 45), clamp(round(base["tmax_c"], 1), -30, 45)),
                           0.5, key=f"t{key}")
    pressure = st.slider("Air pressure (hPa)", 970.0, 1050.0, clamp(round(base["pressure_hpa"], 1), 970, 1050), 0.5,
                         key=f"a{key}")

unchanged = recorded is not None and (tmin, tmax) == (round(recorded["tmin_c"], 1), round(recorded["tmax_c"], 1))
origin_weather = {"tmax_c": tmax, "tmin_c": tmin, "tavg_c": recorded["tavg_c"] if unchanged else (tmin + tmax) / 2,
                  "prcp_mm": prcp, "snow_depth_mm": snow, "wind_speed_kmh": wind, "pressure_hpa": pressure}
snow_unknown = bool(recorded is not None and recorded["snow_depth_method"] == "unknown_zero"
                    and snow == int(recorded["snow_depth_mm"]))

dest_weather, dest_note = None, None
if dest in in_scope:
    dest_recorded = day_weather(dest, flight_date)
    dest_series = dest_recorded if dest_recorded is not None else month_average(dest, flight_date.month)
    dest_weather = {c: float(dest_series[c]) for c in WEATHER_COLS}
    dest_note = (f"Destination weather: recorded at {dest} that day." if dest_recorded is not None
                 else f"Destination weather: {flight_date:%B} average at {dest}.")

leg = route[route["airline_code"] == airline].iloc[0]
row = build_feature_row(airline_code=airline, origin_airport=origin, dest_airport=dest, flight_date=flight_date,
                        dep_hour=dep_hour, distance_mi=float(leg["distance_mi"]),
                        crs_elapsed_min=float(leg["crs_elapsed_min"]), origin_weather=origin_weather,
                        dest_weather=dest_weather, origin_snow_unknown=snow_unknown)
probability = float(model.predict_proba(row)[0])
factors = model.explain(row)

if probability >= model.threshold:
    level, meaning = "High", "Above the level at which the model flags a flight as likely delayed."
elif probability >= 0.6 * model.threshold:
    level, meaning = "Moderate", "Close to the level at which the model flags a flight as likely delayed."
else:
    level, meaning = "Low", "Well below the level at which the model flags a flight as likely delayed."

with result:
    with st.container(border=True):
        st.markdown("Chance of arriving 15 or more minutes late")
        st.markdown(f"<div class='big-number' style='--accent:{accent()}'>{probability:.0%}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"**{level} risk.** {meaning}")
        st.caption(f"{airline_names.get(airline, airline)} on this route: {leg['delay_rate']:.0%} of "
                   f"{int(leg['flights']):,} flights arrived 15 or more minutes late (2018 to 2021).")

    st.subheader("What drives this estimate")
    top = factors.head(5)
    colours = [accent() if v > 0 else NEUTRAL[mode()] for v in top["effect_pp"]]
    fig = go.Figure(go.Bar(x=top["effect_pp"], y=top["factor"], orientation="h", marker_color=colours,
                           text=[f"{v:+.1f} pts" for v in top["effect_pp"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.1f} percentage points<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(zeroline=True, zerolinecolor="rgba(127,127,127,0.5)", showticklabels=False)
    chart(style(fig, height=250))
    st.caption("Percentage points each factor adds to (orange) or removes from (grey) the delay probability.")
    if dest_note:
        st.caption(dest_note)

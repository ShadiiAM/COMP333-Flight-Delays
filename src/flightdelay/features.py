"""Model features: the single definition shared by training, the app and the tests.

The feature values themselves are computed in SQL (sql/pipeline/03_features.sql,
table flight_features). `build_feature_row` recomputes the same formulas for a
flight entered in the app, so training and serving can never drift apart.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "processed" / "flights.duckdb"
MODEL_DIR = ROOT / "models"

TARGET = "is_delayed"

CATEGORICAL = ["airline_code", "origin_airport", "dest_airport"]
SCHEDULE_NUMERIC = [
    "month", "day_of_week", "is_weekend", "crs_dep_hour",
    "dep_hour_sin", "dep_hour_cos", "month_sin", "month_cos",
    "distance_mi", "crs_elapsed_min",
]
ORIGIN_WEATHER = [
    "origin_tmax_c", "origin_tmin_c", "origin_tavg_c", "origin_temp_range_c", "origin_prcp_mm",
    "origin_snow_depth_mm", "origin_wind_speed_kmh", "origin_pressure_hpa", "origin_snow_unknown",
]
DEST_WEATHER = [
    "dest_in_scope", "dest_tmax_c", "dest_tmin_c", "dest_tavg_c", "dest_prcp_mm",
    "dest_snow_depth_mm", "dest_wind_speed_kmh", "dest_pressure_hpa",
]
WEATHER = ORIGIN_WEATHER + DEST_WEATHER

FEATURE_SETS = {
    "schedule": CATEGORICAL + SCHEDULE_NUMERIC,
    "schedule_weather": CATEGORICAL + SCHEDULE_NUMERIC + WEATHER,
}

# Known only after the flight: never allowed as model inputs.
LEAKAGE_COLUMNS = {
    "dep_time_hhmm", "dep_delay_min", "taxi_out_min", "wheels_off_hhmm", "wheels_on_hhmm", "taxi_in_min",
    "arr_time_hhmm", "actual_elapsed_min", "air_time_min", "carrier_delay_min", "weather_delay_min",
    "nas_delay_min", "security_delay_min", "late_aircraft_delay_min", "arr_delay_min", "is_delayed",
    "flight_status", "cancellation_code", "arr_delay_extreme", "times_inconsistent",
}
for _name, _cols in FEATURE_SETS.items():
    assert not LEAKAGE_COLUMNS & set(_cols), f"leakage column in feature set {_name}"


def load_features(con: duckdb.DuckDBPyConnection, where: str = "TRUE") -> pd.DataFrame:
    """Read the model table (all features + target + ids) from DuckDB."""
    cols = ["flight_id", "year", TARGET] + FEATURE_SETS["schedule_weather"]
    df = con.execute(f"SELECT {', '.join(cols)} FROM flight_features WHERE {where}").df()
    return df


def to_model_frame(df: pd.DataFrame, features: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select `features` with the dtypes the model was trained on.

    Categoricals use the exact category lists stored with the model (unseen
    values become missing); booleans become 0/1; numerics become float32.
    """
    out = pd.DataFrame(index=df.index)
    for col in features:
        if col in CATEGORICAL:
            out[col] = pd.Categorical(df[col], categories=categories[col])
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return out


def build_feature_row(
    *,
    airline_code: str,
    origin_airport: str,
    dest_airport: str,
    flight_date: date,
    dep_hour: int,
    distance_mi: float,
    crs_elapsed_min: float,
    origin_weather: dict[str, float],
    dest_weather: dict[str, float] | None,
    origin_snow_unknown: bool = False,
) -> pd.DataFrame:
    """One flight_features-shaped row for a flight entered in the app.

    Same formulas as sql/pipeline/03_features.sql. `origin_weather` /
    `dest_weather` use weather_daily column names (tmax_c, tmin_c, tavg_c,
    prcp_mm, snow_depth_mm, wind_speed_kmh, pressure_hpa); `dest_weather` is
    None when the destination is not one of the scoped airports.
    """
    dow = flight_date.isoweekday()
    row: dict[str, object] = {
        "airline_code": airline_code,
        "origin_airport": origin_airport,
        "dest_airport": dest_airport,
        "month": flight_date.month,
        "day_of_week": dow,
        "is_weekend": dow in (6, 7),
        "crs_dep_hour": dep_hour,
        "dep_hour_sin": math.sin(2 * math.pi * dep_hour / 24),
        "dep_hour_cos": math.cos(2 * math.pi * dep_hour / 24),
        "month_sin": math.sin(2 * math.pi * (flight_date.month - 1) / 12),
        "month_cos": math.cos(2 * math.pi * (flight_date.month - 1) / 12),
        "distance_mi": distance_mi,
        "crs_elapsed_min": crs_elapsed_min,
        "origin_temp_range_c": origin_weather["tmax_c"] - origin_weather["tmin_c"],
        "origin_snow_unknown": origin_snow_unknown,
        "dest_in_scope": dest_weather is not None,
    }
    for key in ("tmax_c", "tmin_c", "tavg_c", "prcp_mm", "snow_depth_mm", "wind_speed_kmh", "pressure_hpa"):
        row[f"origin_{key}"] = origin_weather[key]
        row[f"dest_{key}"] = dest_weather[key] if dest_weather is not None else np.nan
    return pd.DataFrame([row])

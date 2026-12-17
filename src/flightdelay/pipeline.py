"""The final pipeline, stage by stage, in pandas.

Starts from the compact raw extracts in data/colab/ (scripts/export_colab_data.py) and runs
  integrate -> clean -> transform -> select_features -> fit_eval
Every preparation step is a named switch, so a step can be turned off (or a variant added) and
its effect on F1 measured with everything else unchanged. The default step sets reproduce the
Phase 1 SQL pipeline (sql/pipeline/02_clean.sql, 03_features.sql); tests/test_pipeline.py checks
that parity.

Evaluation protocol (identical for every stage):
  * train = 2018-2019 flights; validation = Jan-Jun 2021; test = Jul-Dec 2021;
  * validation and test are FIXED sets of flights with fixed labels (eval_ids.parquet); cleaning
    never removes or relabels them, so every stage is scored on exactly the same rows;
  * one LightGBM configuration, early stopping on validation, threshold = max F1 on validation;
  * main metric: F1 of the delayed class on the test set.

This module is also inlined into the Colab notebook by scripts/build_colab_notebook.py.
"""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flightdelay.evaluation import f1_from_labels, reweighted_threshold, tune_threshold

# ---------------------------------------------------------------- constants

SEED = 42
START, END = pd.Timestamp("2018-01-01"), pd.Timestamp("2021-12-31")
TRAIN_YEARS = (2018, 2019)

STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Puerto Rico": "PR",
    "U.S. Virgin Islands": "VI", "Guam": "GU", "U.S. Pacific Trust Territories and Possessions": "TT",
}
ABBR_TO_STATE = {v: k for k, v in STATES.items()}

# Columns that exist only to drive the cleaning rules or to evaluate; never model inputs.
NOT_FEATURES = {"bts_flight_id", "FlightDate", "ArrDel15", "Cancelled", "Diverted", "DepDelay", "ArrDelay",
                "ActualElapsedTime", "label", "split", "year_", "is_train"}

LGB_PARAMS = dict(objective="binary", metric="auc", learning_rate=0.08, num_leaves=255, min_child_samples=1000,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=10,
                  max_cat_to_onehot=4, verbose=-1, seed=SEED, num_threads=0,
                  deterministic=True, force_row_wise=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_option(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r}; expected one of {allowed}")


# ---------------------------------------------------------------- 0. load

def load_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read the raw extracts. Text columns become pandas categoricals (memory; no values change)."""
    d = Path(data_dir)
    read = lambda name: pq.read_table(d / f"{name}.parquet").to_pandas(strings_to_categorical=True)  # noqa: E731
    raw = {name: read(name) for name in ("flights", "ghcn_daily", "meteostat_daily", "meteostat_cities", "airports",
                                         "airline_names", "eval_ids")}
    raw["flights"]["FlightDate"] = pd.to_datetime(raw["flights"]["FlightDate"])
    return raw


# ---------------------------------------------------------------- 1. integration

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def integrate(raw: dict[str, pd.DataFrame], min_station_days: int = 1300, weather_airports: str = "scoped",
              max_station_km: float | None = None, state_from: str = "city_key",
              meteostat_match: str = "city_state") -> dict[str, pd.DataFrame]:
    """Link the sources.

    Options (the defaults are the Phase 1 rules; the alternatives are what the LLMs proposed):
      weather_airports  "scoped": weather for the 18 departure airports only; "all": for every airport
                        in the flights (destinations too) wherever a source covers it
      max_station_km    None: nearest qualifying GHCN station whatever the distance; a number: no
                        station beyond that distance (weather from Meteostat only)
      state_from        "city_key": state from the BTS city name suffix ("Washington, DC");
                        "airport_state": from OriginState/DestState (the airport's state)
      meteostat_match   "city_state": (city name, state name) equality; "nearest_centroid": the nearest
                        Meteostat city coordinates within 50 km of the airport

    Returns
      flights   the BTS rows unchanged
      airports  one row per airport in the flights: city, coordinates, matched GHCN station, Meteostat station
      weather   one row per scoped airport per day with BOTH sources' raw values side by side
                (ghcn_* in the units stored, meteo_* as published) -- nothing cleaned yet
    """
    check_option("weather_airports", weather_airports, ("scoped", "all"))
    check_option("state_from", state_from, ("city_key", "airport_state"))
    check_option("meteostat_match", meteostat_match, ("city_state", "nearest_centroid"))
    f = raw["flights"]
    # Airports: every origin/destination code; in scope = departure airport of a scoped city.
    ap = pd.concat([f[["Origin", "OriginCityName"]].set_axis(["iata_code", "city_key"], axis=1),
                    f[["Dest", "DestCityName"]].set_axis(["iata_code", "city_key"], axis=1)]).astype(str)
    ap = ap.drop_duplicates("iata_code").reset_index(drop=True)
    ap["in_scope"] = ap["iata_code"].isin(set(f["Origin"].astype(str)))
    oa = raw["airports"].astype({"iata_code": str})[["iata_code", "name", "latitude_deg", "longitude_deg"]]
    ap = ap.merge(oa, on="iata_code", how="left")
    ap["has_weather"] = ap["in_scope"] if weather_airports == "scoped" else ap["latitude_deg"].notna()

    lost = ap.loc[ap["in_scope"] & ap["latitude_deg"].isna(), "iata_code"].tolist()
    if lost:
        raise ValueError(f"departure airports without coordinates: {lost}")

    # Nearest GHCN airport station with enough observed days, by distance from the AIRPORT's coordinates.
    g = raw["ghcn_daily"]
    st = (g.assign(ID=g["ID"].astype(str)).groupby("ID")
          .agg(latitude=("Latitude", "first"), longitude=("Longitude", "first"), n_days=("DATE", "size"))
          .reset_index())
    st = st[st["n_days"] >= min_station_days]
    scoped = ap[ap["has_weather"]]
    dist = haversine_km(scoped["latitude_deg"].to_numpy()[:, None], scoped["longitude_deg"].to_numpy()[:, None],
                        st["latitude"].to_numpy()[None, :], st["longitude"].to_numpy()[None, :])
    ap.loc[scoped.index, "ghcn_station_id"] = st["ID"].to_numpy()[dist.argmin(axis=1)]
    ap.loc[scoped.index, "station_distance_km"] = dist.min(axis=1)
    if max_station_km is not None:
        ap.loc[ap["station_distance_km"] > max_station_km, "ghcn_station_id"] = np.nan

    # City -> Meteostat station on (city name, FULL state name). The state comes from the BTS city key
    # suffix ("Washington, DC"), not from OriginState (the airport's state: DCA/IAD are in VA).
    parts = ap["city_key"].str.extract(r"^(.*), ([A-Z]{2})$")
    ap["city_name"], ap["state_name"] = parts[0], parts[1].map(ABBR_TO_STATE)
    if state_from == "airport_state":
        st_of = pd.concat([f[["Origin", "OriginState"]].set_axis(["iata_code", "st"], axis=1),
                           f[["Dest", "DestState"]].set_axis(["iata_code", "st"], axis=1)]).astype(str)
        ap["state_name"] = ap["iata_code"].map(st_of.drop_duplicates("iata_code").set_index("iata_code")["st"]
                                               ).map(ABBR_TO_STATE)
    mc = raw["meteostat_cities"].astype({"city_name": str, "state": str, "station_id": str})
    if meteostat_match == "city_state":
        ap = ap.merge(mc[["city_name", "state", "station_id"]].rename(
            columns={"state": "state_name", "station_id": "meteostat_station_id"}), on=["city_name", "state_name"],
            how="left")
    else:
        dm = haversine_km(ap["latitude_deg"].to_numpy()[:, None], ap["longitude_deg"].to_numpy()[:, None],
                          mc["latitude"].to_numpy()[None, :], mc["longitude"].to_numpy()[None, :])
        near = np.nanargmin(np.where(np.isnan(dm), np.inf, dm), axis=1)
        ok = np.nanmin(np.where(np.isnan(dm), np.inf, dm), axis=1) <= 50
        ap["meteostat_station_id"] = np.where(ok, mc["station_id"].to_numpy()[near], None)
    ap.loc[~ap["has_weather"], "meteostat_station_id"] = None

    # Weather spine: every scoped airport x every day, both sources joined on (station, date).
    days = pd.date_range(START, END, freq="D")
    sp = ap.loc[ap["has_weather"], ["iata_code", "ghcn_station_id", "meteostat_station_id"]]
    spine = sp.loc[sp.index.repeat(len(days))].reset_index(drop=True)
    spine["date"] = np.tile(days, len(sp))
    gh = g.assign(ID=g["ID"].astype(str), DATE=pd.to_datetime(g["DATE"]))[["ID", "DATE", "TMAX", "TMIN", "PRCP", "EVAP"]]
    gh = gh.rename(columns={"ID": "ghcn_station_id", "DATE": "date"} | {c: f"ghcn_{c}" for c in ("TMAX", "TMIN", "PRCP", "EVAP")})
    md = raw["meteostat_daily"].drop(columns=["city_name"]).copy()
    md["station_id"] = md["station_id"].astype(str)
    md["date"] = pd.to_datetime(md["date"]).dt.normalize()
    md = md.rename(columns={c: f"meteo_{c}" for c in md.columns if c not in ("station_id", "date")})
    md = md.rename(columns={"station_id": "meteostat_station_id"})
    weather = (spine.merge(gh, on=["ghcn_station_id", "date"], how="left")
               .merge(md, on=["meteostat_station_id", "date"], how="left"))
    assert len(weather) == len(spine), "weather join duplicated airport-days"
    return dict(flights=f, airports=ap, weather=weather.drop(columns=["ghcn_station_id", "meteostat_station_id"]))


def arrival_day_offset(f: pd.DataFrame, rule: str = "exact") -> np.ndarray:
    """Days between the scheduled departure date and the scheduled LOCAL arrival date (0 or 1).

    rule="simple": 1 when the arrival clock time is earlier than the departure clock time
    (wrong across time zones: a 07:00 ET departure landing 06:40 CT arrives the same day).
    rule="exact": recovers the time-zone shift from the schedule itself,
        shift = (arr - dep - CRSElapsedTime) mod 1440, taken in [-720, 720) and rounded to 60 min,
        day offset = (dep + CRSElapsedTime + shift - arr) / 1440.
    No time-zone table is needed because the three schedule fields determine it.
    """
    mins = lambda s: (pd.to_numeric(s.astype(str), errors="coerce") // 100 % 24 * 60  # noqa: E731
                      + pd.to_numeric(s.astype(str), errors="coerce") % 100).to_numpy()
    dep, arr = mins(f["CRSDepTime"]), mins(f["CRSArrTime"])
    if rule == "simple":
        return (arr < dep).astype(np.int64)
    dur = f["CRSElapsedTime"].to_numpy(dtype=float)
    shift = np.mod(arr - dep - dur, 1440)
    shift = np.round(np.where(shift >= 720, shift - 1440, shift) / 60) * 60
    off = np.round((dep + dur + shift - arr) / 1440)
    return np.nan_to_num(off, nan=0).clip(0, 1).astype(np.int64)


def attach_weather(flights: pd.DataFrame, weather: pd.DataFrame, airports: pd.DataFrame,
                   lag_days: int = 0, dest_date: str = "departure") -> pd.DataFrame:
    """Join the airport-day weather to each flight: origin_* always, dest_* when the destination has
    weather (NaN otherwise). lag_days=1 uses the previous day's weather instead.
    dest_date="arrival" uses the scheduled local ARRIVAL date for the destination (next day when the
    scheduled arrival clock time is earlier than the departure time)."""
    check_option("dest_date", dest_date, ("departure", "arrival", "arrival_simple"))
    codes = {c: i for i, c in enumerate(airports["iata_code"])}
    w = weather.copy()
    w["key"] = w["iata_code"].map(codes).astype(np.int64) * 100_000 + (w["date"] - START).dt.days
    w = w.drop(columns=["iata_code", "date"]).set_index("key")
    day = (flights["FlightDate"] - START).dt.days.to_numpy() - lag_days
    out = flights.reset_index(drop=True)
    parts = [out]
    next_day = arrival_day_offset(out, rule="exact" if dest_date == "arrival" else "simple") \
        if dest_date != "departure" else np.zeros(len(out), dtype=np.int64)
    for side, col in (("origin", "Origin"), ("dest", "Dest")):
        key = out[col].astype(str).map(codes).to_numpy().astype(np.int64) * 100_000 + day
        if side == "dest":
            key = key + next_day
        part = w.reindex(key).reset_index(drop=True)
        parts.append(part.add_prefix(f"{side}_"))
    res = pd.concat(parts, axis=1)
    assert len(res) == len(flights), "weather join changed the number of flights"
    return res


# ---------------------------------------------------------------- 2a. cleaning

CLEAN_STEPS = (
    "weather_impossible_to_nan",  # values outside physical ranges -> missing
    "weather_units",              # GHCN tenths of degC / mm -> degC / mm (needed to compare the sources)
    "weather_source_fallback",    # one value per variable: GHCN airport station first, Meteostat second
    "weather_fill_precip",        # precipitation missing in both sources -> airport's monthly median
    "weather_fill_wind_pressure",  # gap <= 3 days -> mean of neighbours, else airport's monthly mean
    "weather_snow_rules",         # snow depth missing: warm day -> 0, otherwise 0 + 'unknown' flag
    "drop_empty_columns",         # columns (almost) always empty or constant
    "repair_crs_elapsed",         # scheduled duration off by exactly 24 h -> repaired; <= 0 -> route median
    "recover_target",             # training rows with ArrDelay missing but all times present: recompute
    "drop_inconsistent_train",    # training rows whose time columns contradict each other: excluded
)

# Steps found during the LLM-assisted stage 02a (not in Phase 1; switched on by name).
EXTRA_CLEAN_STEPS = (
    "meteostat_align_dates",      # per airport, shift Meteostat by the day lag (-1/0/+1) that best matches GHCN
    "weather_diurnal_check",      # GHCN day with TMAX - TMIN > 35 degC (impossible) -> both missing
)

# Options that change how a step above works.
CLEAN_SWITCHES = (
    "climatology_from_train_years",  # monthly fill values from 2018-2019 only (needs source fusion + a fill step)
    "invalid_duration_to_nan",       # with repair_crs_elapsed: impossible durations -> NaN, not the route median
)

EMPTY_OR_CONSTANT = ["ghcn_EVAP", "meteo_peak_wind_gust_kmh", "meteo_sunshine_total_min", "Flights", "Duplicate"]


def round1(x):
    """Round to 0.1, halves away from zero (as DuckDB's round(x, 1))."""
    return np.sign(x) * np.floor(np.abs(x) * 10 + 0.5) / 10


def _monthly(r: pd.DataFrame, col: str, how: str, train_only: bool) -> pd.Series:
    """Airport x calendar-month statistic of `col`, broadcast to every row. With train_only the statistic
    is computed from the training years only (no information from the validation/test period)."""
    src = r[col].where(r["date"].dt.year.isin(TRAIN_YEARS)) if train_only else r[col]
    return src.groupby([r["iata_code"], r["date"].dt.month], observed=True).transform(how)


def _interp_or_monthly(w: pd.DataFrame, col: str, max_gap: int = 3, train_only: bool = False
                       ) -> tuple[pd.Series, pd.Series]:
    """Mean of the nearest observed values before and after a gap if both are within `max_gap` days,
    otherwise the airport's mean for that calendar month (rounded to 0.1). Returns (values, method)."""
    w = w.sort_values(["iata_code", "date"])
    obs_date = w["date"].where(w[col].notna())
    g = w.groupby("iata_code", observed=True)
    prev_v, next_v = g[col].ffill(), g[col].bfill()
    prev_d = obs_date.groupby(w["iata_code"], observed=True).ffill()
    next_d = obs_date.groupby(w["iata_code"], observed=True).bfill()
    short = ((w["date"] - prev_d).dt.days <= max_gap) & ((next_d - w["date"]).dt.days <= max_gap)
    clim = _monthly(w, col, "mean", train_only)
    val = w[col].where(w[col].notna(), np.where(short, round1((prev_v + next_v) / 2), round1(clim)))
    method = np.select([w[col].notna(), short], ["observed", "interpolated"], "city_month_mean")
    return val.reindex(w.index), pd.Series(method, index=w.index)


def meteostat_day_lag(w: pd.DataFrame, scale: float = 1.0) -> dict[str, int]:
    """For each airport, the lag k in {-1, 0, 1} for which Meteostat max temperature on day d + k best
    matches GHCN TMAX on day d (mean absolute difference, training years only)."""
    out = {}
    for code, g in w.sort_values("date").groupby("iata_code", observed=True):
        train = g["date"].dt.year.isin(TRAIN_YEARS).to_numpy()
        ghcn = g["ghcn_TMAX"].to_numpy(dtype=float) / scale
        mae = {k: np.nanmean(np.abs(ghcn - g["meteo_max_temp_c"].shift(-k).to_numpy(dtype=float))[train])
               for k in (-1, 0, 1)}
        if all(np.isnan(v) for v in mae.values()):
            continue
        out[code] = min(mae, key=lambda k: (np.nan_to_num(mae[k], nan=np.inf), abs(k)))
    return out


def clean_weather(weather: pd.DataFrame, steps: set[str]) -> pd.DataFrame:
    w = weather.copy()
    t = 10.0 if "weather_units" in steps else 1.0
    if "weather_units" in steps:
        for c in ("ghcn_TMAX", "ghcn_TMIN", "ghcn_PRCP"):
            w[c] = w[c] / t
    if "meteostat_align_dates" in steps:
        w = w.sort_values(["iata_code", "date"]).reset_index(drop=True)
        meteo = [c for c in w.columns if c.startswith("meteo_")]
        for code, k in meteostat_day_lag(w).items():
            if k:
                idx = w.index[w["iata_code"] == code]
                w.loc[idx, meteo] = w.loc[idx, meteo].shift(-k).to_numpy()
    if "weather_diurnal_check" in steps:
        bad = (w["ghcn_TMAX"] - w["ghcn_TMIN"]) > 35 * 10 / t
        w.loc[bad, ["ghcn_TMAX", "ghcn_TMIN"]] = np.nan
    if "weather_impossible_to_nan" in steps:
        rng = {"ghcn_TMAX": (-60 * 10 / t, 60 * 10 / t), "ghcn_TMIN": (-60 * 10 / t, 60 * 10 / t),
               "ghcn_PRCP": (0, 500 * 10 / t),
               "meteo_avg_temp_c": (-60, 60), "meteo_max_temp_c": (-60, 60), "meteo_min_temp_c": (-60, 60),
               "meteo_precipitation_mm": (0, 500), "meteo_snow_depth_mm": (0, 5000),
               "meteo_avg_wind_speed_kmh": (0, 250), "meteo_avg_wind_dir_deg": (0, 360),
               "meteo_avg_sea_level_pres_hpa": (870, 1085)}
        for c, (lo, hi) in rng.items():
            w[c] = w[c].where(w[c].between(lo, hi))
    if "drop_empty_columns" in steps:
        w = w.drop(columns=[c for c in EMPTY_OR_CONSTANT if c in w.columns])
    if "weather_source_fallback" not in steps:
        return w
    # Resolve the two sources into one value per variable (requires comparable units).
    assert "weather_units" in steps, "source fallback needs GHCN converted to degC / mm"
    r = w[["iata_code", "date"]].copy()
    r["tmax_c"] = w["ghcn_TMAX"].fillna(w["meteo_max_temp_c"])
    r["tmin_c"] = w["ghcn_TMIN"].fillna(w["meteo_min_temp_c"])
    r["tavg_c"] = w["meteo_avg_temp_c"].fillna((r["tmax_c"] + r["tmin_c"]) / 2)
    r["prcp_mm"] = w["ghcn_PRCP"].fillna(w["meteo_precipitation_mm"])
    r["snow_depth_mm"] = w["meteo_snow_depth_mm"]
    r["wind_speed_kmh"] = w["meteo_avg_wind_speed_kmh"]
    r["wind_dir_deg"] = w["meteo_avg_wind_dir_deg"]
    r["pressure_hpa"] = w["meteo_avg_sea_level_pres_hpa"]
    r["season"] = w["meteo_season"]
    train_only = "climatology_from_train_years" in steps
    if "weather_fill_precip" in steps:
        r["prcp_mm"] = r["prcp_mm"].fillna(_monthly(r, "prcp_mm", "median", train_only))
    if "weather_fill_wind_pressure" in steps:
        r["wind_speed_kmh"], _ = _interp_or_monthly(r, "wind_speed_kmh", train_only=train_only)
        r["pressure_hpa"], _ = _interp_or_monthly(r, "pressure_hpa", train_only=train_only)
    if "weather_snow_rules" in steps:
        missing = r["snow_depth_mm"].isna()
        r["snow_unknown"] = missing & ~(r["tmin_c"] > 0)
        r["snow_depth_mm"] = r["snow_depth_mm"].fillna(0.0)
    return r


def flight_status(f: pd.DataFrame) -> np.ndarray:
    return np.select([f["Cancelled"] == 1, f["Diverted"] == 1], ["cancelled", "diverted"], "completed")


def clean_flights(f: pd.DataFrame, steps: set[str]) -> pd.DataFrame:
    """Row-level and value-level cleaning of the flights. Adds `target` (training label)."""
    f = f.copy()
    status = flight_status(f)
    completed = status == "completed"
    recovered = f["DepDelay"] + f["ActualElapsedTime"] - f["CRSElapsedTime"]
    arr_delay = f["ArrDelay"].fillna(recovered) if "recover_target" in steps else f["ArrDelay"]
    arr_delay = arr_delay.where(completed)
    gap = (arr_delay - f["DepDelay"]) - (f["ActualElapsedTime"] - f["CRSElapsedTime"])
    one_day_off = completed & ((gap.abs() - 1440).abs() < 0.5)
    if "repair_crs_elapsed" in steps:
        bad = f["CRSElapsedTime"].isna() | (f["CRSElapsedTime"] <= 0)
        median = (f["CRSElapsedTime"].where(f["CRSElapsedTime"] > 0)
                  .groupby([f["Origin"], f["Dest"]], observed=True).transform("median"))
        fill = np.full(len(f), np.nan) if "invalid_duration_to_nan" in steps else median.to_numpy()
        fixed = np.where(bad, fill,
                         np.where(one_day_off, f["ActualElapsedTime"] - (arr_delay - f["DepDelay"]), f["CRSElapsedTime"]))
        f["CRSElapsedTime"] = fixed
    f["target"] = np.where(arr_delay.notna(), (arr_delay >= 15).astype(float), np.nan)
    if "recover_target" not in steps:
        f["target"] = f["ArrDel15"]
    f["times_inconsistent"] = completed & (arr_delay.isna() | ((gap.abs() > 0.5) & ~one_day_off).fillna(False))
    if "drop_empty_columns" in steps:
        f = f.drop(columns=[c for c in EMPTY_OR_CONSTANT if c in f.columns])
    return f


# ---------------------------------------------------------------- 2b. transformation

TRANSFORM_STEPS = (
    "parse_times",      # 'HHMM' text -> scheduled departure/arrival hour and minute (2400 -> 0)
    "cyclic_encoding",  # hour and month as sin/cos (23 h is next to 0 h, December next to January)
    "calendar",         # weekend flag
    "weather_derived",  # temperature range, destination-in-scope flag
    "standard_names",   # readable column names (airline_code, origin_airport, distance_mi, ...)
)


# Proposed by the LLMs in stage 02b (switched on by name).
EXTRA_TRANSFORM_STEPS = (
    "minutes_since_midnight",  # scheduled dep/arr as one numeric value (both LLMs)
    "route",                   # directed origin->destination category (both LLMs)
    "holidays",                # day of year + signed days to the nearest US federal holiday (both LLMs)
    "congestion",              # scheduled departures per origin per day and per origin-hour (both LLMs)
    "weather_interactions",    # freezing precipitation, worst of origin/destination, anomaly vs training climate
    "ids_as_categories",       # numeric identifiers (DOT IDs, airport IDs, WAC, ...) as categories (Codex)
)

NUMERIC_IDS = ["DOT_ID_Marketing_Airline", "DOT_ID_Operating_Airline", "OriginAirportID", "OriginAirportSeqID",
               "OriginCityMarketID", "OriginStateFips", "OriginWac", "DestAirportID", "DestAirportSeqID",
               "DestCityMarketID", "DestStateFips", "DestWac"]


def schedule_load(flights: pd.DataFrame) -> pd.DataFrame:
    """Scheduled departures per origin per day and per origin-hour, counted over EVERY scheduled flight
    (cancelled ones included: the schedule is known in advance). No labels are used."""
    hour = pd.to_numeric(flights["CRSDepTime"].astype(str), errors="coerce") // 100 % 24
    key_day = [flights["Origin"].astype(str), flights["FlightDate"]]
    return pd.DataFrame({
        "bts_flight_id": flights["bts_flight_id"].to_numpy(),
        "origin_day_departures": flights.groupby(key_day)["bts_flight_id"].transform("size").to_numpy(),
        "origin_hour_departures": flights.groupby(key_day + [hour])["bts_flight_id"].transform("size").to_numpy(),
        "dest_day_arrivals_from_scope": flights.groupby([flights["Dest"].astype(str), flights["FlightDate"]]
                                                        )["bts_flight_id"].transform("size").to_numpy(),
    })


def transform(df: pd.DataFrame, steps: set[str]) -> pd.DataFrame:
    df = df.copy()
    if "minutes_since_midnight" in steps:
        for col, name in (("CRSDepTime", "crs_dep_min"), ("CRSArrTime", "crs_arr_min")):
            hhmm = pd.to_numeric(df[col].astype(str), errors="coerce")
            df[name] = (hhmm // 100 % 24) * 60 + hhmm % 100
    if "route" in steps:
        df["route"] = (df["Origin"].astype(str) + "-" + df["Dest"].astype(str)).astype("category")
    if "holidays" in steps:
        from pandas.tseries.holiday import USFederalHolidayCalendar
        hol = USFederalHolidayCalendar().holidays(start="2017-12-01", end="2022-01-31").to_numpy()
        d = df["FlightDate"].to_numpy(dtype="datetime64[D]")
        hol = hol.astype("datetime64[D]")
        pos = np.searchsorted(hol, d)
        nxt = hol[np.minimum(pos, len(hol) - 1)]
        prv = hol[np.maximum(pos - 1, 0)]
        to_next, from_prev = (nxt - d).astype(int), (d - prv).astype(int)
        df["days_to_holiday"] = np.where(to_next <= from_prev, to_next, -from_prev)
        df["day_of_year"] = df["FlightDate"].dt.dayofyear
    if "weather_interactions" in steps and "origin_tmax_c" in df:
        for side in ("origin", "dest"):
            known = df[f"{side}_prcp_mm"].notna() & df[f"{side}_tmin_c"].notna()   # unknown stays NaN, not 0
            flag = ((df[f"{side}_prcp_mm"] > 0) & (df[f"{side}_tmin_c"] <= 0)).astype("float32")
            df[f"{side}_freezing_precip"] = flag.where(known)
        df["max_prcp_mm"] = df[["origin_prcp_mm", "dest_prcp_mm"]].max(axis=1)
        df["max_snow_depth_mm"] = df[["origin_snow_depth_mm", "dest_snow_depth_mm"]].max(axis=1)
        train = df["split"] == "train"
        clim = df[train].groupby([df["Origin"].astype(str), df["Month"]])["origin_tmax_c"].mean()
        key = pd.MultiIndex.from_arrays([df["Origin"].astype(str), df["Month"]])
        df["origin_tmax_anomaly_c"] = df["origin_tmax_c"].to_numpy() - clim.reindex(key).to_numpy()
    if "ids_as_categories" in steps:
        for c in NUMERIC_IDS:
            if c in df:
                df[c] = df[c].astype(str).astype("category")
    if "parse_times" in steps:
        for col, name in (("CRSDepTime", "crs_dep"), ("CRSArrTime", "crs_arr")):
            hhmm = df[col].astype(str).astype(int) if df[col].dtype.name != "category" else \
                pd.Series(df[col].cat.categories.astype(int).to_numpy()[df[col].cat.codes.to_numpy()], index=df.index)
            df[f"{name}_hour"] = (hhmm % 2400) // 100
            df[f"{name}_minute"] = hhmm % 100
            df = df.drop(columns=[col])
    if "cyclic_encoding" in steps:
        hour = df["crs_dep_hour"] if "crs_dep_hour" in df else df["CRSDepTime"].astype(str).astype(int) // 100 % 24
        df["dep_hour_sin"], df["dep_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
        df["month_sin"] = np.sin(2 * np.pi * (df["Month"] - 1) / 12)
        df["month_cos"] = np.cos(2 * np.pi * (df["Month"] - 1) / 12)
    if "calendar" in steps:
        df["is_weekend"] = df["DayOfWeek"].isin([6, 7]).astype(np.int8)
    if "weather_derived" in steps:
        if "origin_tmax_c" in df:
            df["origin_temp_range_c"] = df["origin_tmax_c"] - df["origin_tmin_c"]
        df["dest_in_scope"] = df["Dest"].isin(set(df["Origin"].astype(str))).astype(np.int8)
    if "standard_names" in steps:
        df = df.rename(columns={"Marketing_Airline_Network": "airline_code", "Origin": "origin_airport",
                                "Dest": "dest_airport", "Month": "month", "DayOfWeek": "day_of_week",
                                "DayofMonth": "day_of_month", "Year": "year", "Distance": "distance_mi",
                                "CRSElapsedTime": "crs_elapsed_min"})
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(np.int8)
    return df


# ---------------------------------------------------------------- 2c. feature selection

# Phase 1's final feature list (src/flightdelay/features.py FEATURE_SETS["schedule_weather"]).
PHASE1_FEATURES = [
    "airline_code", "origin_airport", "dest_airport",
    "month", "day_of_week", "is_weekend", "crs_dep_hour", "dep_hour_sin", "dep_hour_cos", "month_sin", "month_cos",
    "distance_mi", "crs_elapsed_min",
    "origin_tmax_c", "origin_tmin_c", "origin_tavg_c", "origin_temp_range_c", "origin_prcp_mm",
    "origin_snow_depth_mm", "origin_wind_speed_kmh", "origin_pressure_hpa", "origin_snow_unknown",
    "dest_in_scope", "dest_tmax_c", "dest_tmin_c", "dest_tavg_c", "dest_prcp_mm",
    "dest_snow_depth_mm", "dest_wind_speed_kmh", "dest_pressure_hpa",
]


def candidate_features(df: pd.DataFrame) -> list[str]:
    """Every column that may be a model input (ids, target, cleaning-only and bookkeeping columns excluded)."""
    skip = NOT_FEATURES | {"target", "times_inconsistent"}
    return [c for c in df.columns if c not in skip]


def select_features(df: pd.DataFrame, keep: list[str] | None = None) -> list[str]:
    keep = PHASE1_FEATURES if keep is None else keep
    missing = [c for c in keep if c not in df.columns]
    assert not missing, f"selected features not in the frame: {missing}"
    return list(keep)


# ---------------------------------------------------------------- frames for the experiments

def check_steps(clean_steps, transform_steps) -> None:
    """Reject misspelt or ineffective step names: they would otherwise be ignored silently."""
    cs, ts = set(clean_steps), set(transform_steps)
    unknown = (cs - {*CLEAN_STEPS, *EXTRA_CLEAN_STEPS, *CLEAN_SWITCHES}) | (ts - {*TRANSFORM_STEPS, *EXTRA_TRANSFORM_STEPS})
    if unknown:
        raise ValueError(f"unknown pipeline steps: {sorted(unknown)}")
    if "invalid_duration_to_nan" in cs and "repair_crs_elapsed" not in cs:
        raise ValueError("invalid_duration_to_nan has no effect without repair_crs_elapsed")
    if "climatology_from_train_years" in cs and not (
            "weather_source_fallback" in cs and cs & {"weather_fill_precip", "weather_fill_wind_pressure"}):
        raise ValueError("climatology_from_train_years has no effect without source fusion and a fill step")
    if "weather_interactions" in ts and "weather_source_fallback" not in cs:
        raise ValueError("weather_interactions needs weather_source_fallback")


def build_frame(integrated: dict[str, pd.DataFrame], eval_ids: pd.DataFrame, clean_steps=(), transform_steps=(),
                weather_lag_days: int = 0, dest_date: str = "departure") -> pd.DataFrame:
    """One modelling table: training rows (2018-2019) + the fixed validation/test rows.

    Cleaning row filters (recover_target, drop_inconsistent_train) act on training rows only;
    validation/test rows and their labels come from eval_ids and are identical in every stage.
    """
    check_steps(clean_steps, transform_steps)
    cs, ts = set(clean_steps), set(transform_steps)
    f = integrated["flights"]
    f = clean_flights(f, cs) if cs else f.assign(target=f["ArrDel15"])
    w = clean_weather(integrated["weather"], cs) if cs else integrated["weather"]
    ev = eval_ids.set_index("bts_flight_id")
    is_eval = f["bts_flight_id"].isin(ev.index)
    train = f["Year"].isin(TRAIN_YEARS) & f["target"].notna()
    if "drop_inconsistent_train" in cs:
        train &= ~f["times_inconsistent"]
    f = f[train | is_eval].copy()
    f["split"] = np.where(f["bts_flight_id"].isin(ev.index), f["bts_flight_id"].map(ev["split"]).astype(object), "train")
    f["label"] = np.where(f["split"] == "train", f["target"], f["bts_flight_id"].map(ev["label"]))
    f = f.drop(columns=["target"])
    df = attach_weather(f, w, integrated["airports"], lag_days=weather_lag_days, dest_date=dest_date)
    if "congestion" in ts:
        load = schedule_load(integrated["flights"]).set_index("bts_flight_id")
        df = df.join(load, on="bts_flight_id")
    if ts:
        df = transform(df, ts)
    return df


def to_matrix(df: pd.DataFrame, features: list[str], mask: np.ndarray, categories: dict[str, list]):
    """Model input for the rows in `mask`: categorical columns use the TRAINING categories (unseen -> NaN),
    everything else becomes float32. Built column by column, so the frame is never copied whole."""
    X = {}
    for c in features:
        col = df[c]
        if c in categories:
            vals = col.astype(str).where(col.notna()) if col.dtype.name != "category" else col
            X[c] = pd.Categorical(np.asarray(vals.astype(object))[mask], categories=categories[c])
        else:
            X[c] = pd.to_numeric(col, errors="raise").to_numpy(dtype="float32")[mask]
    return pd.DataFrame(X)


def train_categories(df: pd.DataFrame, features: list[str]) -> dict[str, list]:
    train = df["split"].to_numpy() == "train"
    return {c: sorted(pd.Series(np.asarray(df[c].astype(object))[train]).dropna().astype(str).unique())
            for c in features if df[c].dtype.name in ("category", "object")}


def fit_eval(df: pd.DataFrame, features: list[str], params: dict | None = None, num_boost_round: int | None = None,
             weight: np.ndarray | None = None, threshold_prior: float | None = None,
             refit_with_valid: bool = False, allow_leakage: bool = False) -> dict:
    """Train LightGBM on split == 'train', early-stop on 'valid', tune the threshold on 'valid' (max F1)
    and score 'test'. Returns scores, threshold, probabilities and the booster.

    threshold_prior: tune the threshold on validation reweighted to this delay rate (label-shift
        correction). The rate should come from training data, never from the test set.
    refit_with_valid: after choosing everything on validation, refit on train + validation with the
        same settings (1.15 x the early-stopped number of trees) and score test with the same threshold.
    allow_leakage: only for the deliberate leakage demonstration.
    """
    t0 = time.time()
    leaked = set(features) & NOT_FEATURES
    if leaked and not allow_leakage:
        raise ValueError(f"columns that must never be model inputs: {sorted(leaked)}")
    cats = train_categories(df, features)
    y = df["label"].to_numpy(dtype=float)
    s = df["split"].to_numpy()
    tr, va, te = s == "train", s == "valid", s == "test"
    params = {**LGB_PARAMS, **(params or {})}
    dtr = lgb.Dataset(to_matrix(df, features, tr, cats), label=y[tr],
                      weight=None if weight is None else weight[tr], free_raw_data=True).construct()
    X_va, X_te = to_matrix(df, features, va, cats), to_matrix(df, features, te, cats)
    for c in cats:   # levels never seen in training become missing: say how many test flights that affects
        new = int(X_te[c].isna().sum() - df.loc[te, c].isna().sum())
        if new:
            log(f"  {c}: {new:,} of {te.sum():,} test flights have a value not seen in training (treated as missing)")
    if num_boost_round is None:
        dva = lgb.Dataset(X_va, label=y[va], reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=4000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        booster = lgb.train(params, dtr, num_boost_round=num_boost_round)
    p_va, p_te = booster.predict(X_va), booster.predict(X_te)
    thr = tune_threshold(y[va], p_va) if threshold_prior is None else reweighted_threshold(y[va], p_va, threshold_prior)
    n_trees = booster.best_iteration or num_boost_round
    if refit_with_valid:
        trva = tr | va
        n_trees = rounds = int(round(n_trees * 1.15))
        full = lgb.Dataset(to_matrix(df, features, trva, cats), label=y[trva], free_raw_data=True)
        booster = lgb.train(params, full, num_boost_round=rounds)
        p_te = booster.predict(X_te)
    from sklearn.metrics import roc_auc_score
    return dict(valid_f1=f1_from_labels(y[va], p_va >= thr), test_f1=f1_from_labels(y[te], p_te >= thr),
                valid_auc=float(roc_auc_score(y[va], p_va)), test_auc=float(roc_auc_score(y[te], p_te)),
                threshold=thr, best_iteration=n_trees, n_train=int(tr.sum()),
                n_features=len(features), seconds=round(time.time() - t0, 1),
                test_ids=df.loc[te, "bts_flight_id"].to_numpy(), test_y=y[te], test_p=p_te, booster=booster,
                valid_ids=df.loc[va, "bts_flight_id"].to_numpy(), valid_y=y[va], valid_p=p_va,
                categories=cats)


# ---------------------------------------------------------------- the agreed final pipeline
# Filled in from the per-stage decisions (prompts/<stage>/README.md). Used by run_stage_experiments.py
# ("final_*" experiments) and by the Colab notebook (scripts/build_colab_notebook.py).
# Feature list proposed by Codex in stage 02c and chosen on validation (decision D02c-1).
CODEX_35 = (["month", "day_of_month", "day_of_week", "airline_code", "Operated_or_Branded_Code_Share_Partners",
             "Operating_Airline", "origin_airport", "dest_airport", "crs_dep_min", "crs_arr_min", "crs_elapsed_min",
             "distance_mi", "days_to_holiday", "day_of_year",
             "origin_day_departures", "origin_hour_departures", "dest_day_arrivals_from_scope"]
            + [f"{side}_{v}" for side in ("origin", "dest") for v in ("tmax_c", "tmin_c", "tavg_c", "prcp_mm",
               "snow_depth_mm", "wind_speed_kmh", "wind_dir_deg", "pressure_hpa", "snow_unknown")])

FINAL = dict(
    integ=dict(weather_airports="all"),                       # D01-1: weather for every destination
    clean=CLEAN_STEPS + ("climatology_from_train_years",),    # D02a-2: leak-free fills (D02a-3: no date alignment)
    transform=TRANSFORM_STEPS + EXTRA_TRANSFORM_STEPS,        # D02b-1: all six LLM transformations as candidates
    features=CODEX_35,                                        # D02c-1: Codex's list, best on validation
    params={},                                                # stage 03: overrides of LGB_PARAMS
    threshold_prior=0.182,                                    # D03-1: validation reweighted to the 2018-19 rate
)

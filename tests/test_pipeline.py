"""Tests for the stage-by-stage pipeline (src/flightdelay/pipeline.py).

Unit tests run anywhere. The data tests need data/colab/ (scripts/export_colab_data.py) and, for the
SQL parity test, data/processed/flights.duckdb; they are skipped on a fresh clone without the data.
"""

from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from flightdelay.evaluation import bootstrap_f1, f1_from_labels, reweighted_threshold, tune_threshold
from flightdelay.features import DB_PATH, ROOT
from flightdelay.pipeline import (CLEAN_STEPS, EXTRA_TRANSFORM_STEPS, FINAL, NOT_FEATURES, PHASE1_FEATURES,
                                  TRANSFORM_STEPS, arrival_day_offset, attach_weather, build_frame, candidate_features,
                                  clean_weather, fit_eval, integrate, load_raw, round1, schedule_load, to_matrix,
                                  train_categories, transform)

COLAB = ROOT / "data" / "colab"
needs_data = pytest.mark.skipif(not (COLAB / "flights.parquet").exists(), reason="data/colab not exported")
needs_db = pytest.mark.skipif(not DB_PATH.exists(), reason="flights.duckdb not built")

POST_DEPARTURE = {"DepTime", "DepDelay", "DepDelayMinutes", "DepDel15", "DepartureDelayGroups", "TaxiOut", "WheelsOff",
                  "WheelsOn", "TaxiIn", "ArrTime", "ArrDelay", "ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
                  "Cancelled", "CancellationCode", "Diverted", "ActualElapsedTime", "AirTime", "CarrierDelay",
                  "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay", "FirstDepTime", "TotalAddGTime",
                  "LongestAddGTime", "Originally_Scheduled_Code_Share_Airline"}


# ---------------------------------------------------------------- unit tests

def test_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y, yhat = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000)
    assert f1_from_labels(y, yhat) == pytest.approx(f1_score(y, yhat))


def test_bootstrap_delta_of_identical_predictions_is_zero():
    rng = np.random.default_rng(1)
    y, yhat = rng.integers(0, 2, 2000), rng.integers(0, 2, 2000)
    b = bootstrap_f1(y, yhat, base=yhat, n_boot=50)
    assert b["delta"] == 0 and b["delta_lo"] == 0 and b["delta_hi"] == 0


def test_bootstrap_interval_is_sensible():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 20_000)
    good, bad = np.where(rng.random(20_000) < 0.8, y, 1 - y), np.where(rng.random(20_000) < 0.6, y, 1 - y)
    big, small = bootstrap_f1(y, good, base=bad, n_boot=200), bootstrap_f1(y[:500], good[:500], n_boot=200)
    assert big["f1_lo"] < big["f1"] < big["f1_hi"] and big["delta_lo"] > 0
    assert big["f1_hi"] - big["f1_lo"] < small["f1_hi"] - small["f1_lo"]      # more flights, narrower interval


def test_reweighted_threshold():
    rng = np.random.default_rng(3)
    y = (rng.random(5000) < 0.14).astype(int)
    p = np.clip(0.14 + 0.1 * y + rng.normal(0, 0.1, 5000), 0, 1)
    assert reweighted_threshold(y, p, y.mean()) == pytest.approx(tune_threshold(y, p))   # same rate: no change
    assert reweighted_threshold(y, p, 0.4) < tune_threshold(y, p)                       # more delays: flag more


def test_threshold_is_tuned_for_f1():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < tune_threshold(y, p) <= 0.8


def test_round1_halves_away_from_zero_like_duckdb():
    x = np.array([2.25, -2.25, 0.25, 11.35])
    assert round1(x).tolist() == pytest.approx([2.3, -2.3, 0.3, 11.4])
    assert np.round(x, 1).tolist() != pytest.approx([2.3, -2.3, 0.3, 11.4])   # numpy rounds halves to even


def test_arrival_date_rule_handles_time_zones():
    f = pd.DataFrame({"CRSDepTime": ["1903", "2330", "2300", "0700"],
                      "CRSArrTime": ["1900", "0130", "0005", "1530"],
                      "CRSElapsedTime": [57.0, 120.0, 245.0, 330.0]})
    # ATL->BHM (ET->CT) lands at an earlier clock time but on the same day; 23:30 -> 01:30 after 120 min is the
    # next day; 23:00 ET + 245 min = 03:05 ET = 00:05 PT, next day; 07:00 PT + 330 min = 15:30 ET, same day.
    assert arrival_day_offset(f, "exact").tolist() == [0, 1, 1, 0]
    assert arrival_day_offset(f, "simple").tolist() == [1, 1, 1, 0]   # the simple clock rule gets ATL->BHM wrong


def test_not_features_contains_every_label_and_cleaning_column():
    assert {"ArrDel15", "ArrDelay", "DepDelay", "Cancelled", "Diverted", "ActualElapsedTime", "label"} <= NOT_FEATURES


def make_weather(days=pd.date_range("2018-01-01", "2021-12-31")) -> pd.DataFrame:
    """Synthetic airport-day weather for one airport in the integrate() layout."""
    n, rng = len(days), np.random.default_rng(4)
    w = pd.DataFrame({"iata_code": "AAA", "date": days, "ghcn_TMAX": rng.integers(100, 300, n).astype(float)})
    w["ghcn_TMIN"], w["ghcn_PRCP"], w["ghcn_EVAP"] = w["ghcn_TMAX"] - 80, rng.integers(0, 50, n).astype(float), np.nan
    for c in ("avg_temp_c", "min_temp_c", "max_temp_c", "precipitation_mm", "snow_depth_mm", "avg_wind_dir_deg",
              "peak_wind_gust_kmh", "sunshine_total_min"):
        w[f"meteo_{c}"] = np.nan
    w["meteo_season"] = "Winter"
    w["meteo_avg_wind_speed_kmh"], w["meteo_avg_sea_level_pres_hpa"] = rng.uniform(5, 30, n), rng.uniform(1000, 1030, n)
    w.loc[w["date"].between("2019-03-05", "2019-03-25"), ["meteo_avg_wind_speed_kmh", "meteo_avg_sea_level_pres_hpa"]] = np.nan
    return w


def test_final_fill_values_do_not_use_the_evaluation_period():
    w, changed = make_weather(), make_weather()
    late = changed["date"].dt.year >= 2020
    changed.loc[late, ["meteo_avg_wind_speed_kmh", "meteo_avg_sea_level_pres_hpa"]] += [20.0, 15.0]
    before_2020 = w["date"].dt.year < 2020
    cols = ["wind_speed_kmh", "pressure_hpa", "prcp_mm"]
    a, b = (clean_weather(x, set(FINAL["clean"])).loc[before_2020, cols] for x in (w, changed))
    pd.testing.assert_frame_equal(a, b)
    a, b = (clean_weather(x, set(CLEAN_STEPS)).loc[before_2020, cols] for x in (w, changed))
    assert not a.equals(b)      # the Phase 1 rule did leak: this is what the final pipeline fixes


def flights_frame() -> pd.DataFrame:
    f = pd.DataFrame({"FlightDate": pd.to_datetime(["2018-12-24", "2018-12-26", "2019-07-04", "2021-07-04"]),
                      "Origin": "AAA", "Dest": ["BBB", "BBB", "CCC", "DDD"], "CRSDepTime": ["0830", "0845", "1200", "2400"],
                      "CRSArrTime": "1400", "CRSElapsedTime": 120.0, "Distance": 500.0, "bts_flight_id": range(4),
                      "split": ["train", "train", "train", "test"], "label": [0, 1, 0, 1]})
    f["Month"], f["DayOfWeek"] = f["FlightDate"].dt.month, f["FlightDate"].dt.dayofweek + 1
    for side in ("origin", "dest"):
        f[f"{side}_tmax_c"], f[f"{side}_tmin_c"] = [10.0, 10, 30, 30], [-2.0, np.nan, 20, 20]
        f[f"{side}_prcp_mm"], f[f"{side}_snow_depth_mm"] = [3.0, 3, 3, np.nan], 0.0
    return f


def test_unknown_weather_is_not_coded_as_no_freezing_precipitation():
    out = transform(flights_frame(), set(TRANSFORM_STEPS + EXTRA_TRANSFORM_STEPS))
    for side in ("origin", "dest"):
        np.testing.assert_array_equal(out[f"{side}_freezing_precip"].to_numpy(dtype=float), [1, np.nan, 0, np.nan])


def test_holiday_distance_and_scheduled_minutes():
    out = transform(flights_frame(), set(TRANSFORM_STEPS + EXTRA_TRANSFORM_STEPS))
    assert out["days_to_holiday"].tolist() == [1, -1, 0, 1]       # 4 July 2021 was a Sunday, observed on the 5th
    assert out["crs_dep_min"].tolist() == [510, 525, 720, 0]      # 2400 = midnight


def test_temperature_anomaly_uses_training_flights_only():
    f, changed = flights_frame(), flights_frame()
    changed.loc[changed["split"] == "test", "origin_tmax_c"] = 99.0
    a, b = (transform(x, set(TRANSFORM_STEPS + EXTRA_TRANSFORM_STEPS))["origin_tmax_anomaly_c"] for x in (f, changed))
    assert a[:3].tolist() == b[:3].tolist() and b[3] == pytest.approx(69.0)    # 99 minus the 30 degC training mean


def test_congestion_counts_ignore_cancellations():
    f = flights_frame().assign(FlightDate=pd.Timestamp("2019-01-01"), Cancelled=[0, 0, 0, 0])
    a, b = schedule_load(f), schedule_load(f.assign(Cancelled=[1, 0, 1, 0]))
    pd.testing.assert_frame_equal(a, b)
    assert a["origin_day_departures"].tolist() == [4] * 4 and a["origin_hour_departures"].tolist() == [2, 2, 1, 1]


def test_weather_is_attached_to_the_right_airport_and_day():
    w = pd.DataFrame({"iata_code": ["AAA", "AAA", "BBB", "BBB"], "t": [1.0, 2, 3, 4],
                      "date": pd.to_datetime(["2019-01-01", "2019-01-02"] * 2)})
    f = pd.DataFrame({"FlightDate": pd.to_datetime(["2019-01-02", "2019-01-02"]), "Origin": "AAA", "Dest": ["BBB", "CCC"]})
    ap = pd.DataFrame({"iata_code": ["AAA", "BBB", "CCC"]})
    same, lag = attach_weather(f, w, ap), attach_weather(f, w, ap, lag_days=1)
    np.testing.assert_array_equal(same[["origin_t", "dest_t"]], [[2, 4], [2, np.nan]])
    np.testing.assert_array_equal(lag[["origin_t", "dest_t"]], [[1, 3], [1, np.nan]])


def test_unseen_categories_become_missing():
    df = pd.DataFrame({"a": ["x", "y", "z"], "split": ["train", "train", "test"]})
    X = to_matrix(df, ["a"], np.array([False, True, True]), train_categories(df, ["a"]))
    assert X[0, 0] == 1 and np.isnan(X[1, 0])          # "y" is category 1; "z" was never seen in training


def test_misspelt_options_and_leaked_columns_are_rejected():
    with pytest.raises(ValueError, match="unknown pipeline steps"):
        build_frame({}, pd.DataFrame(), ("climatology_from_training_years",))
    with pytest.raises(ValueError, match="weather_airports"):
        integrate({}, weather_airports="scope")
    with pytest.raises(ValueError, match="dest_date"):
        attach_weather(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dest_date="arival")
    with pytest.raises(ValueError, match="never be model inputs"):
        fit_eval(pd.DataFrame(), ["month", "DepDelay"])
    assert not set(FINAL["features"]) & (NOT_FEATURES | POST_DEPARTURE)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_allowlist_has_no_post_departure_column():
    export = load_script("export_colab_data")
    assert len(export.PRE_DEPARTURE) == 43 and not set(export.PRE_DEPARTURE) & POST_DEPARTURE
    assert set(export.TARGET + export.CLEANING_ONLY) <= NOT_FEATURES


def test_committed_notebook_matches_the_source_code():
    committed = json.loads((ROOT / "notebooks" / "final_pipeline.ipynb").read_text(encoding="utf-8"))
    generated = load_script("build_colab_notebook").notebook()
    code = lambda nb: ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]  # noqa: E731
    assert code(committed) == code(generated), "run scripts/build_colab_notebook.py"


def test_notebook_download_recovers_from_a_damaged_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cell = next("".join(c["source"]) for c in load_script("build_colab_notebook").notebook()["cells"]
                if "def fetch(" in "".join(c["source"]))
    ns: dict = {"hashlib": __import__("hashlib"), "os": os, "urllib": __import__("urllib.request")}
    exec(cell[cell.index("def sha256("):cell.index("# The extracts must be")], ns)
    (tmp_path / "source.bin").write_bytes(b"good data")
    url, target = (tmp_path / "source.bin").as_uri(), tmp_path / "data" / "f.bin"
    digest = ns["sha256"](tmp_path / "source.bin")
    target.parent.mkdir()
    target.write_bytes(b"good da")                       # what an interrupted download used to leave behind
    ns["fetch"](url, str(target), digest)
    assert target.read_bytes() == b"good data"
    with pytest.raises(ValueError, match="SHA-256"):
        ns["fetch"](url, str(tmp_path / "data" / "g.bin"), "0" * 64)
    assert not (tmp_path / "data" / "g.bin").exists()


# ---------------------------------------------------------------- data tests

@pytest.fixture(scope="module")
def data():
    raw = load_raw(COLAB)
    return raw, integrate(raw)


@needs_data
def test_extract_contains_no_post_departure_feature_column(data):
    raw, _ = data
    leaked = (set(raw["flights"].columns) & POST_DEPARTURE) - NOT_FEATURES
    assert not leaked, leaked


@needs_data
def test_candidate_features_exclude_post_departure_columns(data):
    raw, integ = data
    df = build_frame(integ, raw["eval_ids"])
    assert not set(candidate_features(df)) & POST_DEPARTURE


@needs_data
def test_integration_matches_phase1(data):
    _, integ = data
    a = integ["airports"]
    assert len(a) == 296 and a["in_scope"].sum() == 18
    assert a.loc[a["in_scope"], "ghcn_station_id"].notna().all()
    assert a.loc[a["in_scope"], "meteostat_station_id"].notna().all()
    assert a["station_distance_km"].max() < 40
    assert len(integ["weather"]) == 18 * 1461


@needs_data
def test_every_stage_is_scored_on_the_same_flights_and_labels(data):
    raw, integ = data
    base = build_frame(integ, raw["eval_ids"])
    clean = build_frame(integ, raw["eval_ids"], CLEAN_STEPS, TRANSFORM_STEPS)
    for split, n in (("valid", 635_323), ("test", 821_188)):
        b = base[base["split"] == split].set_index("bts_flight_id")["label"].sort_index()
        c = clean[clean["split"] == split].set_index("bts_flight_id")["label"].sort_index()
        assert len(b) == n and b.index.equals(c.index) and (b == c).all()


@needs_data
@needs_db
def test_phase1_rules_reproduce_the_sql_feature_table(data):
    import duckdb
    raw, integ = data
    df = build_frame(integ, raw["eval_ids"], CLEAN_STEPS, TRANSFORM_STEPS)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        sql = con.execute(f"SELECT flight_id, is_delayed, {', '.join(PHASE1_FEATURES)} FROM flight_features "
                          "WHERE year IN (2018, 2019, 2021)").df().set_index("flight_id")
    assert (df["split"] == "train").sum() == 3_545_263          # = flight_features rows for 2018-2019
    pd_ = df.set_index("bts_flight_id").loc[sql.index]
    assert len(pd_) == len(sql) == 3_545_263 + 1_456_511
    assert (pd_["label"].to_numpy() == sql["is_delayed"].to_numpy()).all()
    for col in PHASE1_FEATURES:
        a, b = pd_[col], sql[col]
        if b.dtype == object or str(a.dtype) == "category":
            assert (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all(), col
        else:
            np.testing.assert_allclose(pd.to_numeric(a, errors="coerce").to_numpy(dtype=float),
                                       pd.to_numeric(b, errors="coerce").to_numpy(dtype=float),
                                       rtol=2e-7, atol=1e-6, err_msg=col)    # 32-bit precision, as the model uses

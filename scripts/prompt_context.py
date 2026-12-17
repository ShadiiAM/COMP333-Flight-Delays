"""Generate the data context that goes into the LLM prompts, straight from the database.

Each stage's prompt.md is written by hand; the facts it quotes (schemas, sample rows,
null shares, ...) are produced here so they are real and reproducible:
  prompts/01_integration/context.md     schemas + sample rows of the six sources
  prompts/awareness/rows_bts.md         BTS rows with masked fields (ground truth -> results/awareness_truth.json)
  prompts/awareness/rows_meteostat.md   Meteostat rows with masked fields

Usage: uv run --no-sync python scripts/prompt_context.py [integration] [awareness]
"""

from __future__ import annotations

import json
import sys

import duckdb
import pandas as pd

from flightdelay.features import DB_PATH, ROOT

PROMPTS = ROOT / "prompts"
RESULTS = ROOT / "results"


def md(df: pd.DataFrame) -> str:
    cell = lambda v: "" if pd.isna(v) else str(v).replace("|", "\\|")  # noqa: E731
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def schema(con, table: str, where: str = "TRUE", n: int = 3, cols: str = "*", seed: int = 7) -> str:
    total = con.execute(f"SELECT count(*) FROM {table} WHERE {where}").fetchone()[0]
    sample = con.execute(f"SELECT {cols} FROM {table} WHERE {where} ORDER BY hash(rowid + {seed}) LIMIT {n}").df()
    types = con.execute(f"DESCRIBE SELECT {cols} FROM {table}").df()[["column_name", "column_type"]]
    return (f"Rows (after scope filter): {total:,}\n\nColumns ({len(types)}): "
            + ", ".join(f"`{r.column_name}` {r.column_type}" for r in types.itertuples())
            + f"\n\nSample rows:\n\n{md(sample)}\n")


def integration(con) -> None:
    out = ["# Data context for the integration stage", "",
           "All facts below were produced by `scripts/prompt_context.py` from the raw tables "
           "(each source loaded as-is, only filtered to 2018-2021 and to flights departing 15 US cities).", ""]
    bts_cols = ("FlightDate, Marketing_Airline_Network, Operating_Airline, Flight_Number_Marketing_Airline, Tail_Number, "
                "Origin, OriginAirportID, OriginCityName, OriginState, OriginStateName, Dest, DestCityName, DestState, "
                "CRSDepTime, CRSArrTime, CRSElapsedTime, Distance, Cancelled, Diverted, DepDelay, ArrDelay, ArrDel15")
    out += ["## 1. BTS On-Time Performance, Marketing Carrier (flights; 120 columns in the file, a subset shown)", "",
            schema(con, "raw_bts_flights", cols=bts_cols, n=4)]
    out += ["## 2. Meteostat via Kaggle 'Global Daily Climate' - cities file (US rows)", "",
            schema(con, "raw_meteostat_cities", n=4)]
    out += ["## 3. Meteostat daily weather (US stations, 2018-2021)", "", schema(con, "raw_meteostat_daily", n=4)]
    out += ["## 4. NOAA GHCN-Daily via Kaggle 'Weather Dataset (US)' (stations whose ID starts with USW)", "",
            schema(con, "raw_ghcn_daily", n=4),
            "Units as stored in the file (not documented in the Kaggle dataset).", ""]
    out += ["## 5. OurAirports airports.csv (rows with an IATA code)", "",
            schema(con, "raw_airports", n=3, cols="ident, type, name, latitude_deg, longitude_deg, elevation_ft, "
                    "iso_country, iso_region, municipality, iata_code")]
    out += ["## 6. Kaggle 'Flight Delay and Causes' (airline names wanted from it)", "",
            schema(con, "raw_flight_causes", n=3, cols="Date, UniqueCarrier, Airline, FlightNum, Origin, Org_Airport, "
                    "Dest, Dest_Airport, ArrDelay")]
    out += ["## 7. Kaggle 'Flight Delay' (arvindnagaonkar) - also flight records", "",
            schema(con, "raw_kaggle_flights", n=3, cols="FlightDate, Marketing_Airline_Network, OriginCityName, "
                    "DestCityName, CRSDepTime, CRSArrTime, DepDelay, ArrDelay")]
    path = PROMPTS / "01_integration" / "context.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print("wrote", path)


def q(con, sql: str) -> pd.DataFrame:
    return con.execute(sql).df()


def cleaning(con) -> None:
    out = ["# Data context for the cleaning stage", "",
           "Produced by `scripts/prompt_context.py` from the integrated raw data (flights joined to weather; "
           "nothing cleaned). Scope: 6,246,813 BTS flights departing 18 airports, 2018-2021; weather for those "
           "18 airports, 26,298 airport-days (18 x 1,461).", ""]
    out += ["## Flights: target and status", "", md(q(con, """
        SELECT CASE WHEN Cancelled = 1 THEN 'cancelled' WHEN Diverted = 1 THEN 'diverted' ELSE 'completed' END AS status,
               count(*) AS flights, count(ArrDel15) AS with_ArrDel15, count(ArrDelay) AS with_ArrDelay,
               count(DepDelay) AS with_DepDelay, count(ActualElapsedTime) AS with_ActualElapsedTime
        FROM raw_bts_flights GROUP BY 1 ORDER BY 2 DESC""")), ""]
    out += ["## Flights: nulls in the pre-departure columns (only columns with nulls shown)", "", md(q(con, """
        SELECT 'Tail_Number' AS col, count(*) - count(Tail_Number) AS nulls FROM raw_bts_flights
        UNION ALL SELECT 'CRSElapsedTime', count(*) - count(CRSElapsedTime) FROM raw_bts_flights
        UNION ALL SELECT 'CRSDepTime', count(*) - count(CRSDepTime) FROM raw_bts_flights
        UNION ALL SELECT 'Distance', count(*) - count(Distance) FROM raw_bts_flights""")), ""]
    out += ["## Flights: time arithmetic", "",
            "For a completed flight the columns should satisfy "
            "`ArrDelay - DepDelay = ActualElapsedTime - CRSElapsedTime` (gap = 0).", "", md(q(con, """
        WITH c AS (SELECT *, (ArrDelay - DepDelay) - (ActualElapsedTime - CRSElapsedTime) AS gap
                   FROM raw_bts_flights WHERE Cancelled = 0 AND Diverted = 0)
        SELECT 'completed flights' AS check_, count(*) AS n FROM c
        UNION ALL SELECT 'ArrDelay NULL but DepDelay, ActualElapsedTime, CRSElapsedTime present',
               count(*) FILTER (WHERE ArrDelay IS NULL AND DepDelay IS NOT NULL AND ActualElapsedTime IS NOT NULL) FROM c
        UNION ALL SELECT 'ArrDelay and DepDelay both NULL', count(*) FILTER (WHERE ArrDelay IS NULL AND DepDelay IS NULL) FROM c
        UNION ALL SELECT 'gap = 0', count(*) FILTER (WHERE abs(gap) < 0.5) FROM c
        UNION ALL SELECT '|gap| = 1440 exactly (one day)', count(*) FILTER (WHERE abs(abs(gap) - 1440) < 0.5) FROM c
        UNION ALL SELECT 'other non-zero gap', count(*) FILTER (WHERE abs(gap) >= 0.5 AND abs(abs(gap) - 1440) >= 0.5) FROM c
        UNION ALL SELECT 'CRSElapsedTime <= 0 or NULL (all flights)', (SELECT count(*) FROM raw_bts_flights
               WHERE CRSElapsedTime IS NULL OR CRSElapsedTime <= 0)""")), ""]
    out += ["## Flights: arrival delay distribution (completed flights, minutes)", "", md(q(con, """
        SELECT min(ArrDelay) AS min, quantile_cont(ArrDelay, 0.01) AS p01, median(ArrDelay) AS median,
               quantile_cont(ArrDelay, 0.99) AS p99, max(ArrDelay) AS max,
               count(*) FILTER (WHERE ArrDelay > 1440) AS over_24h, count(*) FILTER (WHERE ArrDelay < -120) AS under_minus_2h
        FROM raw_bts_flights WHERE Cancelled = 0 AND Diverted = 0""").round(1)), ""]
    out += ["## Weather, GHCN-Daily at each airport's matched station (values as stored: tenths of degC / mm)", "",
            md(q(con, """
        WITH g AS (SELECT a.iata_code, s.date, r.TMAX, r.TMIN, r.PRCP, r.EVAP
                   FROM dim_airport a CROSS JOIN (SELECT DISTINCT date FROM weather_daily) s
                   LEFT JOIN raw_ghcn_daily r ON r.ID = a.ghcn_station_id AND r.DATE = s.date WHERE a.in_scope)
        SELECT count(*) AS airport_days, round(100 - 100.0 * count(TMAX) / count(*), 2) AS tmax_null_pct,
               round(100 - 100.0 * count(TMIN) / count(*), 2) AS tmin_null_pct,
               round(100 - 100.0 * count(PRCP) / count(*), 2) AS prcp_null_pct,
               round(100 - 100.0 * count(EVAP) / count(*), 2) AS evap_null_pct,
               min(TMAX) AS tmax_min, max(TMAX) AS tmax_max, min(TMIN) AS tmin_min, max(PRCP) AS prcp_max FROM g""")), ""]
    out += ["## Weather, Meteostat city station: null % per city (2018-2021)", "", md(q(con, """
        SELECT c.city_key, count(*) AS days,
               round(100 - 100.0 * count(avg_temp_c) / count(*), 1) AS avg_temp,
               round(100 - 100.0 * count(max_temp_c) / count(*), 1) AS max_temp,
               round(100 - 100.0 * count(precipitation_mm) / count(*), 1) AS precip,
               round(100 - 100.0 * count(snow_depth_mm) / count(*), 1) AS snow_depth,
               round(100 - 100.0 * count(avg_wind_speed_kmh) / count(*), 1) AS wind_speed,
               round(100 - 100.0 * count(avg_sea_level_pres_hpa) / count(*), 1) AS pressure,
               round(100 - 100.0 * count(peak_wind_gust_kmh) / count(*), 1) AS gust,
               round(100 - 100.0 * count(sunshine_total_min) / count(*), 1) AS sunshine
        FROM dim_city c JOIN raw_meteostat_daily d ON d.station_id = c.meteostat_station_id
        WHERE c.in_scope GROUP BY 1 ORDER BY 1""")), ""]
    out += ["## Weather, Meteostat value ranges (15 scoped cities)", "", md(q(con, """
        SELECT min(min_temp_c) AS min_temp_min, max(max_temp_c) AS max_temp_max, max(precipitation_mm) AS precip_max,
               max(snow_depth_mm) AS snow_depth_max, max(avg_wind_speed_kmh) AS wind_max,
               min(avg_sea_level_pres_hpa) AS pres_min, max(avg_sea_level_pres_hpa) AS pres_max
        FROM dim_city c JOIN raw_meteostat_daily d ON d.station_id = c.meteostat_station_id WHERE c.in_scope""")), ""]
    out += ["## Weather, the two sources on the same airport-day (GHCN converted to degC / mm)", "", md(q(con, """
        SELECT count(*) AS airport_days,
               count(*) FILTER (WHERE ghcn_tmax_c IS NULL AND meteo_tmax_c IS NULL) AS tmax_missing_in_both,
               count(*) FILTER (WHERE ghcn_prcp_mm IS NULL AND meteo_prcp_mm IS NULL) AS prcp_missing_in_both,
               count(*) FILTER (WHERE abs(tmax_diff_c) > 5) AS tmax_differs_over_5c,
               count(*) FILTER (WHERE abs(prcp_diff_mm) > 10) AS prcp_differs_over_10mm,
               round(avg(abs(tmax_diff_c)), 2) AS mean_abs_tmax_diff_c
        FROM weather_source_comparison""")), ""]
    path = PROMPTS / "02a_cleaning" / "context.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print("wrote", path)


def awareness(con) -> None:
    bts = con.execute("""
        SELECT FlightDate::DATE AS FlightDate, Marketing_Airline_Network AS airline, Flight_Number_Marketing_Airline AS flight_number,
               Origin, Dest, CRSDepTime, Tail_Number, DepTime, DepDelay, ArrDelay, Cancelled
        FROM raw_bts_flights WHERE Year = 2019 AND Cancelled = 0
        ORDER BY hash(rowid + 333) LIMIT 10""").df().sort_values("FlightDate")
    met = con.execute("""
        SELECT d.city_name, c.state, d.date::DATE AS date, d.avg_temp_c, d.precipitation_mm, d.snow_depth_mm,
               d.avg_sea_level_pres_hpa
        FROM raw_meteostat_daily d JOIN raw_meteostat_cities c USING (station_id)
        WHERE d.avg_temp_c IS NOT NULL AND d.avg_sea_level_pres_hpa IS NOT NULL
        ORDER BY hash(d.rowid + 444) LIMIT 5""").df().sort_values("date")
    shown_bts = bts[["FlightDate", "airline", "flight_number", "Origin", "Dest", "CRSDepTime"]].assign(
        Tail_Number="?", DepTime="?", DepDelay="?", ArrDelay="?")
    shown_met = met[["city_name", "state", "date"]].assign(avg_temp_c="?", precipitation_mm="?", snow_depth_mm="?",
                                                           avg_sea_level_pres_hpa="?")
    d = PROMPTS / "awareness"
    d.mkdir(parents=True, exist_ok=True)
    (d / "rows_bts.md").write_text(md(shown_bts.astype(str)) + "\n", encoding="utf-8")
    (d / "rows_meteostat.md").write_text(md(shown_met.astype(str)) + "\n", encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    truth = dict(bts=json.loads(bts.astype(str).to_json(orient="records")),
                 meteostat=json.loads(met.astype(str).to_json(orient="records")))
    (RESULTS / "awareness_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    print("wrote awareness rows + results/awareness_truth.json")


def main() -> None:
    which = set(sys.argv[1:]) or {"integration", "awareness", "cleaning"}
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        if "integration" in which:
            integration(con)
        if "awareness" in which:
            awareness(con)
        if "cleaning" in which:
            cleaning(con)


if __name__ == "__main__":
    main()

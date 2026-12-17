"""Export the compact raw extracts the final pipeline (and the Colab notebook) starts from.

The full sources are ~11 GB; Colab cannot download them. This writes the *raw* tables
already filtered to the project scope by sql/pipeline/01_raw.sql -- no cleaning, no
unit conversion, no imputation -- to data/colab/ as zstd Parquet:

  flights.parquet        scoped BTS flights: pre-departure columns (allowlist) + target ArrDel15
                         + the few post-departure columns the cleaning rules need (status,
                         target recovery, time consistency). Those are never model inputs.
  ghcn_daily.parquet     GHCN-Daily airport stations (USW...), 2018-2021, values in tenths as stored
  meteostat_daily.parquet, meteostat_cities.parquet   Meteostat, US stations
  airports.parquet       OurAirports rows with an IATA code
  airline_names.parquet  distinct (code, name) pairs from Flight Delay and Causes
  eval_ids.parquet       the fixed validation / test flights and their labels, shared by every stage

Usage: uv run --no-sync python scripts/export_colab_data.py
"""

from __future__ import annotations

import duckdb

from flightdelay.features import DB_PATH, ROOT

OUT = ROOT / "data" / "colab"

# Known before departure (schedule, identity, route). Everything else in BTS is either
# recorded during/after the flight or describes a change made to it (e.g. the
# "Originally_Scheduled_Code_Share_*" columns: filled for 593 flights, 45 % of them delayed).
PRE_DEPARTURE = [
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek", "FlightDate",
    "Marketing_Airline_Network", "Operated_or_Branded_Code_Share_Partners", "DOT_ID_Marketing_Airline",
    "IATA_Code_Marketing_Airline", "Flight_Number_Marketing_Airline",
    "Operating_Airline", "DOT_ID_Operating_Airline", "IATA_Code_Operating_Airline", "Tail_Number",
    "Flight_Number_Operating_Airline",
    "OriginAirportID", "OriginAirportSeqID", "OriginCityMarketID", "Origin", "OriginCityName", "OriginState",
    "OriginStateFips", "OriginStateName", "OriginWac",
    "DestAirportID", "DestAirportSeqID", "DestCityMarketID", "Dest", "DestCityName", "DestState",
    "DestStateFips", "DestStateName", "DestWac",
    "CRSDepTime", "DepTimeBlk", "CRSArrTime", "ArrTimeBlk", "CRSElapsedTime", "Flights", "Distance",
    "DistanceGroup", "Duplicate",
]
TARGET = ["ArrDel15"]
# Needed only by the cleaning rules (flight status, recovering a missing target, checking the
# time arithmetic). Dropped before modelling in every stage.
CLEANING_ONLY = ["Cancelled", "Diverted", "DepDelay", "ArrDelay", "ActualElapsedTime"]

QUERIES = {
    "flights": f"SELECT bts_flight_id, {', '.join(PRE_DEPARTURE + TARGET + CLEANING_ONLY)} FROM raw_bts_flights",
    "ghcn_daily": "SELECT * FROM raw_ghcn_daily",
    "meteostat_daily": "SELECT * FROM raw_meteostat_daily",
    "meteostat_cities": "SELECT * FROM raw_meteostat_cities",
    "airports": "SELECT * FROM raw_airports",
    "airline_names": """SELECT UniqueCarrier, Airline, count(*) AS n_rows FROM raw_flight_causes
                        GROUP BY ALL ORDER BY UniqueCarrier, n_rows DESC""",
    "eval_ids": """SELECT flight_id AS bts_flight_id,
                          CASE WHEN month <= 6 THEN 'valid' ELSE 'test' END AS split,
                          is_delayed::INT AS label
                   FROM flight_features WHERE year = 2021 ORDER BY flight_id""",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for name, query in QUERIES.items():
            target = OUT / f"{name}.parquet"
            con.execute(f"COPY ({query}) TO '{target.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
            rows, cols = con.execute(f"SELECT count(*), (SELECT count(*) FROM (DESCRIBE SELECT * FROM "
                                     f"read_parquet('{target.as_posix()}'))) FROM read_parquet('{target.as_posix()}')"
                                     ).fetchone()
            print(f"{name:18s} {rows:>10,} rows {cols:>3} cols {target.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()

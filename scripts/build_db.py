"""Build data/processed/flights.duckdb from data/raw (raw -> clean -> features).

Runs sql/pipeline/01_raw.sql, 02_clean.sql, 03_features.sql in order, then runs
sanity checks and exports: Section B stats CSV, small reference CSVs (committed
to git) and Delta Lake tables (bronze/silver/gold).

Usage (from anywhere):
    uv run python scripts/build_db.py                  # full rebuild
    uv run python scripts/build_db.py --from clean     # keep raw tables, rebuild clean + features
    uv run python scripts/build_db.py --no-export      # skip stats / CSV / Delta exports

Close DataGrip's connection to the DB first: DuckDB allows only one writer.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "processed" / "flights.duckdb"
SQL_DIR = ROOT / "sql" / "pipeline"
DELTA_DIR = ROOT / "data" / "processed" / "delta"
REFERENCE_DIR = ROOT / "reference"
STATS_PATH = ROOT / "report" / "stats" / "dataset_stats.csv"

STAGES = {"raw": "01_raw.sql", "clean": "02_clean.sql", "features": "03_features.sql"}

RAW_FILES = [  # a path may be a glob (one stats row for all matching files)
    ("BTS On-Time Performance, Marketing Carrier (transtats.bts.gov)", "data/raw/bts_ontime/bts_*.parquet"),
    ("Flight Delay (Kaggle: arvindnagaonkar/flight-delay)", "data/raw/flight_delay/Flight_Delay.parquet"),
    ("Flight Delay (Kaggle: arvindnagaonkar/flight-delay)", "data/raw/flight_delay/features_added.parquet"),
    ("Global Daily Climate (Kaggle: guillemservera/global-daily-climate-data)", "data/raw/global_daily_climate/daily_weather.parquet"),
    ("Global Daily Climate (Kaggle: guillemservera/global-daily-climate-data)", "data/raw/global_daily_climate/cities.csv"),
    ("Global Daily Climate (Kaggle: guillemservera/global-daily-climate-data)", "data/raw/global_daily_climate/countries.csv"),
    ("Weather Dataset US / GHCN-Daily (Kaggle: nachiketkamod/weather-dataset-us)", "data/raw/weather_us/Weather Data (US).csv"),
    ("Flight Delay and Causes (Kaggle: undersc0re/flight-delay-and-causes)", "data/raw/flight_delay_causes/Flight_delay.csv"),
    ("OurAirports (ourairports.com open data)", "data/raw/ourairports/airports.csv"),
]

# (Delta table name, source query, partition columns)
DELTA_EXPORTS = [
    ("bronze_raw_bts_flights", "SELECT * FROM raw_bts_flights", ["Year"]),
    ("silver_flights_clean", "SELECT * FROM flights_clean", ["year"]),
    ("silver_weather_daily", "SELECT * FROM weather_daily", None),
    ("gold_flight_features", "SELECT * FROM flight_features", ["year"]),
]

REFERENCE_EXPORTS = {
    "dim_city.csv": "SELECT * FROM dim_city ORDER BY in_scope DESC, city_key",
    "dim_airport.csv": "SELECT * FROM dim_airport ORDER BY city_key, iata_code",
    "dim_weather_station.csv": "SELECT * FROM dim_weather_station ORDER BY station_id",
    "dim_airline.csv": "SELECT * FROM dim_airline ORDER BY airline_code",
}

# (description, query returning one scalar, predicate on that scalar)
CHECKS = [
    ("raw_bts_flights months loaded (48)", "SELECT count(DISTINCT (Year, Month)) FROM raw_bts_flights", lambda v: v == 48),
    ("raw_bts_flights bts_flight_id unique", "SELECT count(*) - count(DISTINCT bts_flight_id) FROM raw_bts_flights", lambda v: v == 0),
    ("scoped cities with a Meteostat station (15)", "SELECT count(*) FROM dim_city WHERE in_scope AND meteostat_station_id IS NOT NULL", lambda v: v == 15),
    ("scoped airports (18), all with a GHCN station", "SELECT count(*) FILTER (WHERE ghcn_station_id IS NOT NULL) FROM dim_airport WHERE in_scope", lambda v: v == 18),
    ("max airport→station distance km (<= 40)", "SELECT max(station_distance_km) FROM dim_airport", lambda v: v is not None and v <= 40),
    ("weather_daily rows (18 x 1461 = 26298)", "SELECT count(*) FROM weather_daily", lambda v: v == 26_298),
    ("flights_clean rows == raw_bts_flights rows", "SELECT (SELECT count(*) FROM flights_clean) - (SELECT count(*) FROM raw_bts_flights)", lambda v: v == 0),
    ("is_delayed agrees with BTS ArrDel15 (mismatches)", "SELECT count(*) FROM flights_clean f JOIN raw_bts_flights r ON r.bts_flight_id = f.flight_id WHERE NOT f.arr_delay_imputed AND f.is_delayed IS DISTINCT FROM (r.ArrDel15 = 1)", lambda v: v == 0),
    ("Kaggle rows found in BTS (>= 99%)", "SELECT avg((n_candidates > 0)::INT) FROM record_linkage_kaggle_bts", lambda v: v >= 0.99),
    ("BTS flights arriving 1–14 min late found in Kaggle (0)", "SELECT count(*) FROM flights_clean WHERE in_kaggle AND arr_delay_min BETWEEN 1 AND 14", lambda v: v == 0),
    ("inconsistent-time flights (< 0.01%)", "SELECT avg(times_inconsistent::INT) FROM flights_clean WHERE flight_status = 'completed'", lambda v: v < 0.0001),
    ("flight_features rows == completed, consistent flights", "SELECT (SELECT count(*) FROM flight_features) - (SELECT count(*) FROM flights_clean WHERE flight_status = 'completed' AND NOT times_inconsistent)", lambda v: v == 0),
    ("time arithmetic holds after repair", "SELECT count(*) FROM flights_clean WHERE flight_status = 'completed' AND NOT times_inconsistent AND crs_elapsed_method <> 'route_median' AND abs(arr_delay_min - dep_delay_min - (actual_elapsed_min - crs_elapsed_min)) > 0.5", lambda v: v == 0),
    ("delayed share (~0.2)", "SELECT avg(is_delayed::INT) FROM flight_features", lambda v: 0.1 < v < 0.3),
    ("origin tmax null share (< 1%)", "SELECT avg((origin_tmax_c IS NULL)::INT) FROM flight_features", lambda v: v < 0.01),
    ("dest weather present only when dest_in_scope", "SELECT count(*) FROM flight_features WHERE NOT dest_in_scope AND dest_tmax_c IS NOT NULL", lambda v: v == 0),
]


def split_statements(sql: str) -> list[str]:
    """Split a SQL script on semicolons that end a line (our files never put ';' inside strings)."""
    statements, current = [], []
    for line in sql.splitlines():
        current.append(line)
        if line.rstrip().endswith(";"):
            stmt = "\n".join(current).strip()
            if any(l.strip() and not l.strip().startswith("--") for l in current):
                statements.append(stmt)
            current = []
    tail = "\n".join(current).strip()
    if tail and any(l.strip() and not l.strip().startswith("--") for l in current):
        statements.append(tail)
    return statements


def label(stmt: str) -> str:
    code = " ".join(l.strip() for l in stmt.splitlines() if l.strip() and not l.strip().startswith("--"))
    return code[:90]


def scalar(con: duckdb.DuckDBPyConnection, query: str):
    return con.execute(query).fetchall()[0][0]


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return scalar(con, f"SELECT count(*) FROM duckdb_tables() WHERE table_name = '{name}'") > 0


def run_stage(con: duckdb.DuckDBPyConnection, stage: str) -> None:
    path = SQL_DIR / STAGES[stage]
    print(f"\n=== {stage}: {path.relative_to(ROOT)} ===")
    for stmt in split_statements(path.read_text()):
        t0 = time.time()
        con.execute(stmt)
        print(f"  {time.time() - t0:6.1f}s  {label(stmt)}")


def run_checks(con: duckdb.DuckDBPyConnection) -> bool:
    print("\n=== checks ===")
    ok = True
    for desc, query, pred in CHECKS:
        try:
            value = scalar(con, query)
        except duckdb.Error as e:  # table from a later stage not built yet
            print(f"  SKIP  {desc}: {str(e).splitlines()[0]}")
            continue
        passed = pred(value)
        ok &= passed
        shown = f"{value:.4f}" if isinstance(value, float) else value
        print(f"  {'PASS' if passed else 'FAIL'}  {desc}: {shown}")
    return ok


def export_stats(con: duckdb.DuckDBPyConnection) -> None:
    print(f"\n=== stats -> {STATS_PATH.relative_to(ROOT)} ===")
    rows = []
    for dataset, rel in RAW_FILES:
        reader = "read_parquet" if rel.endswith(".parquet") else "read_csv_auto"
        source = f"{reader}('{rel}', union_by_name = true)" if "*" in rel else f"{reader}('{rel}')"
        paths = sorted(ROOT.glob(rel))
        n_rows = scalar(con, f"SELECT count(*) FROM {source}")
        n_cols = len(con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall())
        size_mb = sum(os.path.getsize(p) for p in paths) / 1e6
        rows.append(["source_file", dataset, rel, len(paths), n_rows, n_cols, round(size_mb, 1)])
        print(f"  {rel}: {len(paths)} file(s), {n_rows:,} rows, {n_cols} cols, {size_mb:,.1f} MB")
    for (name,) in con.execute("SELECT table_name FROM duckdb_tables() WHERE NOT temporary ORDER BY table_name").fetchall():
        n_rows = scalar(con, f'SELECT count(*) FROM "{name}"')
        n_cols = scalar(con, f"SELECT count(*) FROM duckdb_columns() WHERE table_name = '{name}'")
        rows.append(["db_table", name.split("_")[0], name, None, n_rows, n_cols, None])
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STATS_PATH.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "dataset_or_layer", "name", "files", "rows", "columns", "size_mb"])
        w.writerows(rows)


def export_reference(con: duckdb.DuckDBPyConnection) -> None:
    print(f"\n=== reference CSVs -> {REFERENCE_DIR.relative_to(ROOT)}/ ===")
    REFERENCE_DIR.mkdir(exist_ok=True)
    for filename, query in REFERENCE_EXPORTS.items():
        con.execute(f"COPY ({query}) TO '{REFERENCE_DIR / filename}' (HEADER, DELIMITER ',')")
        print(f"  {filename}")


def export_delta(con: duckdb.DuckDBPyConnection) -> None:
    from deltalake import write_deltalake

    print(f"\n=== Delta Lake -> {DELTA_DIR.relative_to(ROOT)}/ ===")
    for name, query, partition_by in DELTA_EXPORTS:
        t0 = time.time()
        target = DELTA_DIR / name
        if target.exists():
            shutil.rmtree(target)
        # Stream record batches so multi-million-row tables are never fully materialized in memory.
        write_deltalake(str(target), con.execute(query).to_arrow_reader(), partition_by=partition_by)
        print(f"  {time.time() - t0:6.1f}s  {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=list(STAGES), default="raw",
                        help="first stage to (re)build; earlier stages are kept from the existing DB")
    parser.add_argument("--until", dest="stop", choices=list(STAGES), default="features",
                        help="last stage to build")
    parser.add_argument("--no-export", action="store_true", help="skip stats, reference CSV and Delta exports")
    args = parser.parse_args()

    os.chdir(ROOT)  # SQL files use paths relative to the project root
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.start == "raw" and DB_PATH.exists():
        DB_PATH.unlink()  # FK-referenced tables can't be replaced in place, so rebuild from scratch

    t_start = time.time()
    con = duckdb.connect(str(DB_PATH))
    stages = list(STAGES)
    for stage in stages[stages.index(args.start):stages.index(args.stop) + 1]:
        run_stage(con, stage)

    ok = run_checks(con)
    if not args.no_export:
        export_stats(con)
        if table_exists(con, "flight_features"):
            export_reference(con)
            export_delta(con)
    con.close()
    print(f"\nDone in {time.time() - t_start:.0f}s -> {DB_PATH.relative_to(ROOT)}  ({'all checks passed' if ok else 'SOME CHECKS FAILED'})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

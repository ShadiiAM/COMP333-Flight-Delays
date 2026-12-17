-- =====================================================================
-- Section B — dataset summary (run against data/processed/flights.duckdb)
-- Each query is preceded by "-- name:" and "-- title:" lines, used by
-- scripts/run_analysis.py to write report/analysis/b_datasets.md.
-- Per-file sizes/rows/columns of the raw downloads: report/stats/dataset_stats.csv
-- =====================================================================

-- name: b_db_tables
-- title: Tables in the DuckDB database by layer (rows and columns)
SELECT CASE WHEN table_name LIKE 'raw\_%' ESCAPE '\' OR table_name LIKE 'ref\_%' ESCAPE '\' THEN '1 raw'
            WHEN table_name = 'flight_features' THEN '3 features'
            ELSE '2 clean' END AS layer,
       table_name, estimated_size AS row_count, column_count
FROM duckdb_tables()
ORDER BY layer, table_name;

-- name: b_source_coverage
-- title: Date coverage and size of each source after scoping (2018–2021, 15 origin cities)
SELECT 'Flights — BTS On-Time Performance' AS source, min(FlightDate)::VARCHAR AS first_date, max(FlightDate)::VARCHAR AS last_date,
       count(*) AS row_count, count(DISTINCT Origin) AS origin_airports, count(DISTINCT Dest) AS destination_airports
FROM raw_bts_flights
UNION ALL
SELECT 'Flights — Kaggle copy', min(FlightDate), max(FlightDate), count(*), NULL, NULL
FROM raw_kaggle_flights
UNION ALL
SELECT 'Meteostat daily (US cities)', min(date)::DATE::VARCHAR, max(date)::DATE::VARCHAR, count(*), NULL, NULL
FROM raw_meteostat_daily
UNION ALL
SELECT 'GHCN-Daily (USW airport stations)', min(DATE)::VARCHAR, max(DATE)::VARCHAR, count(*), NULL, NULL
FROM raw_ghcn_daily
UNION ALL
SELECT 'Flight Delay and Causes', min(Date)::VARCHAR, max(Date)::VARCHAR, count(*), count(DISTINCT Origin), count(DISTINCT Dest)
FROM raw_flight_causes
UNION ALL
SELECT 'OurAirports (all airports with an IATA code)', NULL, NULL, count(*), NULL, NULL
FROM raw_airports;

-- name: b_scope_airports
-- title: The 18 scoped departure airports (15 cities) — flights and weather stations
SELECT a.city_key, a.iata_code, a.airport_name,
       (SELECT count(*) FROM flights_clean f WHERE f.origin_airport = a.iata_code) AS departures,
       a.ghcn_station_id, a.station_distance_km, c.meteostat_station_id
FROM dim_airport a
JOIN dim_city c USING (city_key)
WHERE a.in_scope
ORDER BY departures DESC;

-- name: b_flight_status
-- title: Flight status in the BTS data (cancelled and diverted flights have no arrival delay → no target)
SELECT flight_status,
       coalesce(CASE cancellation_code WHEN 'A' THEN 'A carrier' WHEN 'B' THEN 'B weather'
                                       WHEN 'C' THEN 'C national air system' WHEN 'D' THEN 'D security' END, '') AS cancellation_reason,
       count(*) AS flights,
       round(100 * count(*) / sum(count(*)) OVER (), 2) AS pct
FROM flights_clean
GROUP BY ALL
ORDER BY flight_status, cancellation_reason;

-- name: b_arr_delay_gap
-- title: Data limitation of the Kaggle copy — it contains no flight that arrived 1–14 min late (BTS does)
SELECT CASE WHEN arr_delay_min < 0 THEN '1 early (< 0)'
            WHEN arr_delay_min = 0 THEN '2 exactly on time (0)'
            WHEN arr_delay_min BETWEEN 1 AND 14 THEN '3 slightly late (1–14)'
            ELSE '4 delayed (>= 15)' END AS arrival_bucket,
       count(*) AS bts_completed_flights,
       count(*) FILTER (WHERE in_kaggle) AS also_in_kaggle,
       round(100 * avg(in_kaggle::INT), 2) AS pct_in_kaggle
FROM flights_clean
WHERE flight_status = 'completed' AND arr_delay_min IS NOT NULL
GROUP BY 1
ORDER BY 1;

-- name: b_target_balance
-- title: Target class balance (is_delayed = arrival delay >= 15 min) by year — model table
SELECT year, count(*) AS flights, sum(is_delayed::INT) AS delayed,
       round(100 * avg(is_delayed::INT), 1) AS pct_delayed
FROM flight_features
GROUP BY ROLLUP (year)
ORDER BY year NULLS LAST;

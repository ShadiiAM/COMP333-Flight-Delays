-- =====================================================================
-- Section D — data preparation: nulls, outliers, transformations
-- (run against data/processed/flights.duckdb)
-- Output: report/analysis/d_preparation.md via scripts/run_analysis.py
-- =====================================================================

-- ---------------------------------------------------------------------
-- D.1 Null data
-- ---------------------------------------------------------------------

-- name: d_null_profile_flights
-- title: BTS flight columns with missing values (scoped data)
SELECT column_name, column_type, null_percentage
FROM (SUMMARIZE raw_bts_flights)
WHERE null_percentage > 0
ORDER BY null_percentage DESC;

-- name: d_null_flights_by_status
-- title: Structural nulls — which flight columns are missing depends on the flight status
SELECT CASE WHEN Cancelled = 1 THEN 'cancelled' WHEN Diverted = 1 THEN 'diverted' ELSE 'completed' END AS flight_status,
       count(*) AS flights,
       round(100 * avg((DepTime IS NULL)::INT), 1)      AS pct_deptime_null,
       round(100 * avg((ArrTime IS NULL)::INT), 1)      AS pct_arrtime_null,
       round(100 * avg((ArrDelay IS NULL)::INT), 2)     AS pct_arrdelay_null,
       round(100 * avg((CarrierDelay IS NULL)::INT), 1) AS pct_cause_columns_null,
       round(100 * avg((CancellationCode IS NULL)::INT), 1) AS pct_cancellation_code_null
FROM raw_bts_flights
GROUP BY 1
ORDER BY flights DESC;

-- name: d_null_cause_columns
-- title: "Not applicable" nulls — delay-cause columns are NULL exactly for completed flights that were not delayed → 0
SELECT CASE WHEN ArrDelay >= 15 THEN 'delayed (>= 15)' ELSE 'not delayed' END AS completed_flights,
       count(*) AS flights,
       count(*) FILTER (WHERE CarrierDelay IS NULL) AS cause_columns_null
FROM raw_bts_flights
WHERE Cancelled = 0 AND Diverted = 0 AND ArrDelay IS NOT NULL
GROUP BY 1;

-- name: d_null_arr_delay_imputed
-- title: Completed flights with NULL ArrDelay — imputed from ArrDelay = DepDelay + ActualElapsed − CRSElapsed, or excluded when DepDelay is also missing
SELECT f.arr_delay_imputed, f.times_inconsistent, count(*) AS flights,
       min(f.flight_date) AS first_date, max(f.flight_date) AS last_date,
       string_agg(DISTINCT f.airline_code, ', ') AS airlines
FROM flights_clean f
JOIN raw_bts_flights r ON r.bts_flight_id = f.flight_id
WHERE f.flight_status = 'completed' AND r.ArrDelay IS NULL
GROUP BY ALL;

-- name: d_null_arr_delay_examples
-- title: Examples of the ArrDelay imputation
SELECT r.bts_flight_id, r.FlightDate, r.Marketing_Airline_Network, r.Origin, r.Dest,
       r.DepDelay, r.CRSElapsedTime, r.ActualElapsedTime, r.ArrDelay AS raw_arr_delay,
       f.arr_delay_min AS imputed_arr_delay, f.is_delayed
FROM raw_bts_flights r
JOIN flights_clean f ON f.flight_id = r.bts_flight_id
WHERE f.flight_status = 'completed' AND r.ArrDelay IS NULL
ORDER BY f.arr_delay_imputed DESC, r.FlightDate
LIMIT 6;

-- name: d_null_profile_meteostat
-- title: Null percentage per Meteostat column (15 scoped cities, 2018–2021)
SELECT column_name, column_type, null_percentage
FROM (SUMMARIZE SELECT d.* EXCLUDE (station_id, city_name, date, season)
                FROM raw_meteostat_daily d
                JOIN dim_city c ON c.meteostat_station_id = d.station_id
                WHERE c.in_scope)
ORDER BY null_percentage DESC;

-- name: d_null_profile_ghcn
-- title: Null percentage per GHCN column (the matched airport stations)
SELECT column_name, column_type, null_percentage
FROM (SUMMARIZE SELECT g.TMAX, g.TMIN, g.PRCP, g.EVAP
                FROM raw_ghcn_daily g
                WHERE g.ID IN (SELECT ghcn_station_id FROM dim_airport WHERE in_scope))
ORDER BY null_percentage DESC;

-- name: d_null_disguised
-- title: Disguised nulls — Flight Delay and Causes uses the text '#N/A' for unknown airport names
SELECT 'Org_Airport' AS column_name, count(*) FILTER (WHERE Org_Airport = '#N/A') AS placeholder_rows,
       count(*) FILTER (WHERE Org_Airport IS NULL) AS real_null_rows,
       count(DISTINCT Origin) FILTER (WHERE Org_Airport = '#N/A') AS airports_affected
FROM raw_flight_causes
UNION ALL
SELECT 'Dest_Airport', count(*) FILTER (WHERE Dest_Airport = '#N/A'), count(*) FILTER (WHERE Dest_Airport IS NULL),
       count(DISTINCT Dest) FILTER (WHERE Dest_Airport = '#N/A')
FROM raw_flight_causes;

-- name: d_null_by_city
-- title: Meteostat null rate by city — snow depth is missing systematically in Honolulu and Boston
SELECT c.city_key,
       round(100 * avg((d.snow_depth_mm IS NULL)::INT), 1)          AS snow_depth_null_pct,
       round(100 * avg((d.avg_wind_speed_kmh IS NULL)::INT), 1)     AS wind_speed_null_pct,
       round(100 * avg((d.avg_sea_level_pres_hpa IS NULL)::INT), 1) AS pressure_null_pct,
       round(100 * avg((d.avg_wind_dir_deg IS NULL)::INT), 1)       AS wind_dir_null_pct,
       round(100 * avg((d.peak_wind_gust_kmh IS NULL)::INT), 1)     AS gust_null_pct
FROM raw_meteostat_daily d
JOIN dim_city c ON c.meteostat_station_id = d.station_id
WHERE c.in_scope
GROUP BY c.city_key
ORDER BY snow_depth_null_pct DESC, c.city_key;

-- name: d_null_ghcn_missing_days
-- title: GHCN station-days missing entirely (1,461 expected per station)
SELECT s.station_id, string_agg(DISTINCT a.iata_code, ', ') AS airports,
       1461 - count(DISTINCT g.DATE) AS missing_days,
       count(DISTINCT g.DATE) FILTER (WHERE g.DATE IS NOT NULL AND g.PRCP IS NULL) AS prcp_null_days
FROM dim_weather_station s
JOIN dim_airport a ON a.ghcn_station_id = s.station_id
LEFT JOIN raw_ghcn_daily g ON g.ID = s.station_id
GROUP BY s.station_id
HAVING missing_days > 0 OR prcp_null_days > 0
ORDER BY missing_days DESC, prcp_null_days DESC;

-- name: d_null_handling_summary
-- title: How every value in weather_daily was obtained (observed vs. imputed, by method)
SELECT variable, method, count(*) AS airport_days, round(100 * count(*) / any_value(n), 2) AS pct
FROM (
  SELECT 'snow_depth' AS variable, snow_depth_method AS method, count(*) OVER () AS n FROM weather_daily
  UNION ALL SELECT 'wind_speed', wind_speed_method, count(*) OVER () FROM weather_daily
  UNION ALL SELECT 'pressure', pressure_method, count(*) OVER () FROM weather_daily
  UNION ALL SELECT 'precipitation', prcp_source, count(*) OVER () FROM weather_daily
  UNION ALL SELECT 'temperature', temp_source, count(*) OVER () FROM weather_daily
)
GROUP BY ALL
ORDER BY variable, airport_days DESC;

-- name: d_null_examples_snow
-- title: Snow depth imputation examples — raw Meteostat value vs cleaned value
SELECT w.iata_code, w.date, m.snow_depth_mm AS raw_snow_depth_mm, w.tmin_c,
       w.snow_depth_mm AS cleaned_snow_depth_mm, w.snow_depth_method
FROM weather_daily w
JOIN dim_airport a USING (iata_code)
JOIN dim_city c ON c.city_key = a.city_key
LEFT JOIN raw_meteostat_daily m ON m.station_id = c.meteostat_station_id AND m.date::DATE = w.date
WHERE w.snow_depth_method <> 'observed'
QUALIFY row_number() OVER (PARTITION BY w.snow_depth_method ORDER BY w.iata_code, w.date) <= 3
ORDER BY w.snow_depth_method, w.iata_code, w.date;

-- name: d_null_examples_wind_pressure
-- title: Wind speed / pressure imputation examples — short gaps interpolated, long gaps use the monthly mean
WITH ex AS (
  SELECT w.iata_code, w.date, 'wind_speed' AS variable, m.avg_wind_speed_kmh AS raw_value,
         w.wind_speed_kmh AS cleaned_value, w.wind_speed_method AS method
  FROM weather_daily w JOIN dim_airport a USING (iata_code) JOIN dim_city c ON c.city_key = a.city_key
  LEFT JOIN raw_meteostat_daily m ON m.station_id = c.meteostat_station_id AND m.date::DATE = w.date
  WHERE w.wind_speed_method <> 'observed'
  UNION ALL
  SELECT w.iata_code, w.date, 'pressure', m.avg_sea_level_pres_hpa, w.pressure_hpa, w.pressure_method
  FROM weather_daily w JOIN dim_airport a USING (iata_code) JOIN dim_city c ON c.city_key = a.city_key
  LEFT JOIN raw_meteostat_daily m ON m.station_id = c.meteostat_station_id AND m.date::DATE = w.date
  WHERE w.pressure_method <> 'observed'
)
SELECT * FROM ex
QUALIFY row_number() OVER (PARTITION BY variable, method ORDER BY iata_code, date) <= 2
ORDER BY variable, method, iata_code, date;

-- name: d_null_example_interpolation_context
-- title: Interpolation in context — Denver pressure around a short gap (observed neighbours + filled day)
WITH gap AS (
  SELECT iata_code, date FROM weather_daily
  WHERE iata_code = 'DEN' AND pressure_method = 'interpolated'
  ORDER BY date LIMIT 1
)
SELECT w.iata_code, w.date, m.avg_sea_level_pres_hpa AS raw_pressure_hpa, w.pressure_hpa AS cleaned_pressure_hpa, w.pressure_method
FROM weather_daily w
JOIN gap g ON g.iata_code = w.iata_code AND w.date BETWEEN g.date - INTERVAL 3 DAY AND g.date + INTERVAL 3 DAY
JOIN dim_airport a ON a.iata_code = w.iata_code
JOIN dim_city c ON c.city_key = a.city_key
LEFT JOIN raw_meteostat_daily m ON m.station_id = c.meteostat_station_id AND m.date::DATE = w.date
ORDER BY w.date;

-- name: d_null_example_prcp_both_missing
-- title: Precipitation missing in both sources → monthly median of that airport
SELECT s.iata_code, s.date, s.ghcn_prcp_mm, s.meteo_prcp_mm, w.prcp_mm AS cleaned_prcp_mm, w.prcp_source
FROM weather_source_comparison s
JOIN weather_daily w USING (iata_code, date)
WHERE w.prcp_source = 'city_month_median';

-- name: d_null_dest_weather
-- title: Structural nulls — destination weather in flight_features (left NULL; imputed + flagged at model time)
SELECT dest_in_scope, count(*) AS flights,
       count(*) FILTER (WHERE dest_tmax_c IS NULL) AS dest_weather_null,
       round(100 * avg((dest_tmax_c IS NULL)::INT), 1) AS pct_null
FROM flight_features
GROUP BY ALL
ORDER BY dest_in_scope DESC;

-- ---------------------------------------------------------------------
-- D.2 Outliers
-- ---------------------------------------------------------------------

-- name: d_outlier_flights_summary
-- title: Univariate outlier detection on flight columns (completed flights) — IQR (1.5×) and z-score (|z| > 3)
WITH long AS (
  UNPIVOT (SELECT arr_delay_min, dep_delay_min, taxi_out_min, taxi_in_min, crs_elapsed_min, distance_mi
           FROM flights_clean WHERE flight_status = 'completed')
  ON COLUMNS(*) INTO NAME variable VALUE value
),
s AS (
  SELECT variable, quantile_cont(value, 0.25) AS q1, quantile_cont(value, 0.75) AS q3,
         avg(value) AS mu, stddev_pop(value) AS sd
  FROM long GROUP BY variable
)
SELECT variable, round(min(value), 1) AS min_, round(any_value(q1), 1) AS q1, round(any_value(q3), 1) AS q3,
       round(max(value), 1) AS max_,
       round(any_value(q1) - 1.5 * (any_value(q3) - any_value(q1)), 1) AS iqr_lower,
       round(any_value(q3) + 1.5 * (any_value(q3) - any_value(q1)), 1) AS iqr_upper,
       round(100 * avg((value < q1 - 1.5 * (q3 - q1) OR value > q3 + 1.5 * (q3 - q1))::INT), 2) AS pct_iqr_outliers,
       round(100 * avg((abs(value - mu) / sd > 3)::INT), 2) AS pct_z_outliers
FROM long JOIN s USING (variable)
GROUP BY variable
ORDER BY pct_iqr_outliers DESC;

-- name: d_outlier_weather_summary
-- title: Weather outliers — z-score computed within each airport (climates differ), |z| > 3
WITH long AS (
  UNPIVOT (SELECT iata_code, tmax_c, tmin_c, prcp_mm, snow_depth_mm, wind_speed_kmh, pressure_hpa FROM weather_daily)
  ON COLUMNS(* EXCLUDE (iata_code)) INTO NAME variable VALUE value
),
z AS (
  SELECT *, (value - avg(value) OVER w) / nullif(stddev_pop(value) OVER w, 0) AS z
  FROM long
  WINDOW w AS (PARTITION BY iata_code, variable)
)
SELECT variable, round(min(value), 1) AS min_, round(max(value), 1) AS max_,
       count(*) FILTER (WHERE abs(z) > 3) AS airport_days_abs_z_gt_3,
       round(100 * avg((abs(z) > 3)::INT), 2) AS pct
FROM z
GROUP BY variable
ORDER BY pct DESC;

-- name: d_outlier_weather_examples
-- title: Most extreme weather days (largest within-airport z-score per variable) — real events, kept
WITH long AS (
  UNPIVOT (SELECT iata_code, date, tmax_c, tmin_c, prcp_mm, snow_depth_mm, wind_speed_kmh, pressure_hpa FROM weather_daily)
  ON COLUMNS(* EXCLUDE (iata_code, date)) INTO NAME variable VALUE value
),
z AS (
  SELECT *, (value - avg(value) OVER w) / nullif(stddev_pop(value) OVER w, 0) AS z
  FROM long
  WINDOW w AS (PARTITION BY iata_code, variable)
)
SELECT variable, iata_code, date, value, round(z, 1) AS z_score
FROM z
QUALIFY row_number() OVER (PARTITION BY variable ORDER BY abs(z) DESC) <= 2
ORDER BY variable, abs(z) DESC;

-- name: d_outlier_delay_examples
-- title: Extreme arrival delays (flagged arr_delay_extreme, kept: the target is still valid)
(SELECT flight_id, flight_date, airline_code, origin_airport, dest_airport, crs_dep_hhmm,
        dep_delay_min, arr_delay_min, weather_delay_min, is_delayed
 FROM flights_clean WHERE arr_delay_min IS NOT NULL ORDER BY arr_delay_min DESC LIMIT 4)
UNION ALL
(SELECT flight_id, flight_date, airline_code, origin_airport, dest_airport, crs_dep_hhmm,
        dep_delay_min, arr_delay_min, weather_delay_min, is_delayed
 FROM flights_clean WHERE arr_delay_min IS NOT NULL ORDER BY arr_delay_min ASC LIMIT 3);

-- name: d_outlier_extreme_flag_counts
-- title: Rows flagged as extreme delays
SELECT count(*) FILTER (WHERE arr_delay_min > 1440) AS more_than_24h_late,
       count(*) FILTER (WHERE arr_delay_min < -120) AS more_than_2h_early,
       count(*) FILTER (WHERE arr_delay_extreme) AS flagged_total
FROM flights_clean;

-- name: d_outlier_elapsed_handling
-- title: Invalid scheduled durations / time columns — repaired from the time-arithmetic FD, route median, or excluded
SELECT flight_status, crs_elapsed_method, arr_delay_imputed, times_inconsistent, count(*) AS flights
FROM flights_clean
WHERE crs_elapsed_method <> 'observed' OR times_inconsistent OR arr_delay_imputed
GROUP BY ALL
ORDER BY flights DESC;

-- name: d_outlier_fd_repair_examples
-- title: FD repair — CRSElapsedTime off by exactly one day (1440 min), fixed as ActualElapsed − (ArrDelay − DepDelay)
SELECT r.bts_flight_id, r.FlightDate, r.Origin, r.Dest,
       r.CRSElapsedTime AS raw_crs_elapsed, f.crs_elapsed_min AS repaired_crs_elapsed,
       r.ActualElapsedTime, r.DepDelay, r.ArrDelay, f.crs_elapsed_method
FROM raw_bts_flights r
JOIN flights_clean f ON f.flight_id = r.bts_flight_id
WHERE f.crs_elapsed_method IN ('fd_repair', 'route_median')
ORDER BY f.crs_elapsed_method, r.bts_flight_id
LIMIT 12;

-- name: d_outlier_inconsistent_examples
-- title: Not repairable — schedule fields contradict each other, so the target is unreliable (excluded from features)
SELECT flight_id, flight_date, origin_airport, dest_airport, crs_dep_hhmm, crs_arr_hhmm,
       crs_elapsed_min, actual_elapsed_min, dep_delay_min, arr_delay_min,
       (arr_delay_min - dep_delay_min) - (actual_elapsed_min - crs_elapsed_min) AS time_gap_min
FROM flights_clean
WHERE times_inconsistent AND arr_delay_min IS NOT NULL
ORDER BY abs(time_gap_min) DESC
LIMIT 6;

-- name: d_outlier_route_elapsed
-- title: Contextual outliers — scheduled duration far from the route norm (route-level |z| > 6)
WITH z AS (
  SELECT flight_id, flight_date, origin_airport, dest_airport, crs_elapsed_min, crs_elapsed_method,
         avg(crs_elapsed_min) OVER w AS route_mean,
         (crs_elapsed_min - avg(crs_elapsed_min) OVER w) / nullif(stddev_pop(crs_elapsed_min) OVER w, 0) AS z
  FROM flights_clean
  WINDOW w AS (PARTITION BY origin_airport, dest_airport)
)
SELECT flight_id, flight_date, origin_airport, dest_airport, crs_elapsed_min, crs_elapsed_method,
       round(route_mean, 1) AS route_mean_min, round(z, 1) AS z_score
FROM z
WHERE abs(z) > 6
ORDER BY abs(z) DESC
LIMIT 8;

-- ---------------------------------------------------------------------
-- D.3 Transformations
-- ---------------------------------------------------------------------

-- name: d_tx_time_parsing
-- title: HHMM text ('0005') → hour / minute; '2400' (midnight at end of day) normalised to hour 0
(SELECT DISTINCT ON (r.CRSArrTime) r.FlightDate, f.day_of_week,
        r.CRSArrTime AS raw_crs_arr_text, f.crs_arr_hhmm, f.crs_arr_hour, f.crs_arr_minute
 FROM raw_bts_flights r JOIN flights_clean f ON f.flight_id = r.bts_flight_id
 WHERE r.CRSArrTime IN ('0005', '0905', '1530', '2359')
 ORDER BY r.CRSArrTime)
UNION ALL
(SELECT r.FlightDate, f.day_of_week, r.CRSArrTime, f.crs_arr_hhmm, f.crs_arr_hour, f.crs_arr_minute
 FROM raw_bts_flights r JOIN flights_clean f ON f.flight_id = r.bts_flight_id
 WHERE r.CRSArrTime = '2400' LIMIT 2);

-- name: d_tx_hhmm_2400_count
-- title: How often the non-standard 2400 time appears
SELECT count(*) FILTER (WHERE CRSDepTime = '2400') AS crs_dep_2400,
       count(*) FILTER (WHERE CRSArrTime = '2400') AS crs_arr_2400
FROM raw_bts_flights;

-- name: d_tx_cyclic
-- title: Cyclic encoding of departure hour — 23 h and 0 h end up close together
SELECT DISTINCT crs_dep_hour, round(dep_hour_sin, 3) AS dep_hour_sin, round(dep_hour_cos, 3) AS dep_hour_cos
FROM flight_features
WHERE crs_dep_hour IN (0, 6, 12, 18, 23)
ORDER BY crs_dep_hour;

-- name: d_tx_columns
-- title: Column-level transformations from raw_bts_flights to flight_features
SELECT * FROM (VALUES
  ('CRSDepTime / CRSArrTime (zero-padded HHMM text)', 'crs_*_hhmm INT, crs_*_hour, crs_*_minute, dep_hour_sin/cos', 'cast, split, 2400→0, cyclic encoding'),
  ('FlightDate, Month, DayOfWeek', 'calendar features, is_weekend, month_sin/cos', 'cyclic encoding'),
  ('Cancelled, Diverted (0/1 floats)', 'flight_status', 'combined into one categorical'),
  ('ArrDelay', 'is_delayed BOOLEAN', 'binarised target (>= 15 min), completed flights only'),
  ('ArrDelayMinutes, ArrDel15, DepDelayMinutes, DepDel15', '(not kept)', 'redundant: derived FDs'),
  ('Delay-cause columns (NULL when not delayed)', 'carrier/weather/nas/security/late_aircraft_delay_min', 'NULL → 0 for completed flights'),
  ('Marketing_Airline_Network', 'airline_code → dim_airline', 'renamed, FK'),
  ('Origin / Dest (IATA)', 'origin_airport / dest_airport → dim_airport', 'FK; city via dim_airport (FD Origin → city)'),
  ('GHCN TMAX/TMIN/PRCP (tenths)', 'tmax_c / tmin_c / prcp_mm', 'unit conversion ÷10'),
  ('Meteostat + GHCN (two sources)', 'weather_daily → origin_*/dest_* features', 'conflict resolution + join on (airport, date)'),
  ('tmax_c, tmin_c', 'origin_temp_range_c', 'derived feature'),
  ('post-flight columns (DepTime, TaxiOut, *Delay causes…)', '(excluded from features)', 'target leakage')
) t(source_column, result, transformation);

-- name: d_tx_delay_rate_by_weather
-- title: Sanity check of the integrated features — delay rate rises with origin precipitation and snow
SELECT CASE WHEN origin_snow_depth_mm > 0 THEN '4 snow on ground'
            WHEN origin_prcp_mm = 0 THEN '1 dry'
            WHEN origin_prcp_mm < 10 THEN '2 light precip (<10 mm)'
            ELSE '3 heavy precip (>=10 mm)' END AS origin_weather,
       count(*) AS flights,
       round(100 * avg(is_delayed::INT), 1) AS pct_delayed
FROM flight_features
GROUP BY 1
ORDER BY 1;

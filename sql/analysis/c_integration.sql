-- =====================================================================
-- Section C — data integration cases (run against data/processed/flights.duckdb)
-- Output: report/analysis/c_integration.md via scripts/run_analysis.py
-- =====================================================================

-- name: c_state_name_mapping
-- title: Schema mismatch — Meteostat stores full state names, BTS city keys use "City, ST"; mapped through ref_state
SELECT m.station_id, m.city_name, m.state AS meteostat_state, c.state_abbr, c.city_key AS bts_city_key
FROM dim_city c
JOIN raw_meteostat_cities m ON m.station_id = c.meteostat_station_id
WHERE c.in_scope
ORDER BY c.city_key;

-- name: c_bts_state_vs_city
-- title: Inconsistency inside BTS — the state column is where the airport is, the city name is the market city
WITH ap AS (
  SELECT DISTINCT Origin AS iata_code, OriginCityName AS city_key, OriginState AS state_column FROM raw_bts_flights
  UNION
  SELECT DISTINCT Dest, DestCityName, DestState FROM raw_bts_flights
)
SELECT iata_code, city_key, regexp_extract(city_key, ', ([A-Z]{2})$', 1) AS state_in_city_name, state_column
FROM ap
WHERE regexp_extract(city_key, ', ([A-Z]{2})$', 1) <> state_column
ORDER BY city_key, iata_code;

-- name: c_homonym_cities
-- title: Homonyms — joining BTS cities to Meteostat on city name alone matches the wrong state
SELECT d.city_key AS bts_city,
       m.city_name || ', ' || s.state_abbr AS wrong_meteostat_city,
       m.station_id AS wrong_station
FROM dim_city d
JOIN raw_meteostat_cities m ON m.city_name = d.city_name
JOIN ref_state s ON s.state_name = m.state
WHERE s.state_abbr <> d.state_abbr
ORDER BY d.city_key;

-- name: c_match_strategy_counts
-- title: Name-only vs (name, state) matching between BTS cities and Meteostat
SELECT 'city name only' AS strategy, count(*) AS matched_pairs,
       count(*) FILTER (WHERE s.state_abbr <> d.state_abbr) AS wrong_matches
FROM dim_city d
JOIN raw_meteostat_cities m ON m.city_name = d.city_name
JOIN ref_state s ON s.state_name = m.state
UNION ALL
SELECT 'city name + state', count(*), 0
FROM dim_city d
WHERE d.meteostat_station_id IS NOT NULL;

-- name: c_multi_airport_cities
-- title: One BTS city name, several airports — weather is therefore joined per airport, not per city
SELECT a.city_key, a.iata_code, a.airport_name,
       count(f.flight_id) AS departures,
       a.ghcn_station_id, a.station_distance_km
FROM dim_airport a
LEFT JOIN flights_clean f ON f.origin_airport = a.iata_code
WHERE a.in_scope AND a.city_key IN (SELECT city_key FROM dim_airport WHERE in_scope GROUP BY 1 HAVING count(*) > 1)
GROUP BY ALL
ORDER BY a.city_key, departures DESC;

-- name: c_airport_name_mismatch
-- title: OurAirports municipality vs BTS city name for the scoped airports
SELECT a.iata_code, a.airport_name, a.city_key AS bts_city,
       r.municipality AS ourairports_municipality, r.iso_region,
       r.municipality = split_part(a.city_key, ', ', 1) AS exact_name_match
FROM dim_airport a
JOIN raw_airports r USING (iata_code)
WHERE a.in_scope
ORDER BY exact_name_match, a.city_key;

-- name: c_airports_missing_reference
-- title: BTS airports that OurAirports does not know (no name / coordinates → NULL)
SELECT a.iata_code, a.bts_airport_id, a.city_key,
       (SELECT count(*) FROM flights_clean f WHERE f.dest_airport = a.iata_code) AS arriving_flights
FROM dim_airport a
WHERE a.airport_name IS NULL
ORDER BY arriving_flights DESC;

-- name: c_station_choice
-- title: Spatial join — nearest GHCN station to the city centre vs to the airport
WITH centre AS (
  SELECT c.city_key,
         arg_min(s.station_id, haversine_km(m.latitude, m.longitude, s.latitude, s.longitude)) AS centre_station,
         min(haversine_km(m.latitude, m.longitude, s.latitude, s.longitude)) AS centre_km
  FROM dim_city c
  JOIN raw_meteostat_cities m ON m.station_id = c.meteostat_station_id
  CROSS JOIN raw_ghcn_stations s
  WHERE c.in_scope AND s.n_days >= 1300
  GROUP BY c.city_key
)
SELECT a.city_key, a.iata_code,
       centre.centre_station AS nearest_to_city_centre, round(centre.centre_km, 1) AS centre_km,
       a.ghcn_station_id AS nearest_to_airport, a.station_distance_km AS airport_km,
       centre.centre_station <> a.ghcn_station_id AS wrong_if_city_centre_used
FROM dim_airport a
JOIN centre USING (city_key)
WHERE a.in_scope
ORDER BY wrong_if_city_centre_used DESC, a.city_key, a.iata_code;

-- name: c_unit_conversion
-- title: Unit mismatch — GHCN stores tenths of °C / mm (Boston Logan, Jan 2018 bomb cyclone)
SELECT g.ID AS station_id, g.DATE AS date,
       g.TMAX AS raw_tmax_tenths, g.TMAX / 10.0 AS tmax_c,
       g.TMIN AS raw_tmin_tenths, g.TMIN / 10.0 AS tmin_c,
       g.PRCP AS raw_prcp_tenths, g.PRCP / 10.0 AS prcp_mm,
       w.tmax_c AS meteostat_tmax_c, w.prcp_mm AS meteostat_prcp_mm
FROM raw_ghcn_daily g
JOIN dim_airport a ON a.ghcn_station_id = g.ID
JOIN dim_city c ON c.city_key = a.city_key
LEFT JOIN (SELECT station_id, date::DATE AS date, max_temp_c AS tmax_c, precipitation_mm AS prcp_mm
           FROM raw_meteostat_daily) w
  ON w.station_id = c.meteostat_station_id AND w.date = g.DATE
WHERE a.iata_code = 'BOS' AND g.DATE BETWEEN DATE '2018-01-02' AND DATE '2018-01-06'
ORDER BY g.DATE;

-- name: c_weather_conflicts_by_airport
-- title: Value conflicts between the two weather sources (|Δtmax| or |Δtmin| > 5 °C, or |Δprcp| > 10 mm)
SELECT coalesce(iata_code, 'ALL') AS iata_code,
       CASE WHEN grouping(iata_code) = 1 THEN 'all 18 airports' ELSE any_value(city_key) END AS city_key,
       count(*) FILTER (WHERE is_conflict) AS conflict_days,
       round(avg(abs(tmax_diff_c)), 2) AS mean_abs_tmax_diff_c,
       round(avg(abs(tmin_diff_c)), 2) AS mean_abs_tmin_diff_c,
       round(avg(tmin_diff_c), 2) AS mean_tmin_bias_ghcn_minus_meteo,
       round(avg(abs(prcp_diff_mm)), 2) AS mean_abs_prcp_diff_mm
FROM weather_source_comparison
GROUP BY ROLLUP (iata_code)
ORDER BY conflict_days DESC;

-- name: c_weather_conflict_examples
-- title: Largest conflicts — Denver cold fronts (city station 30 km from DIA) and Austin night-time heat island
(SELECT * EXCLUDE (is_conflict) FROM weather_source_comparison
 WHERE iata_code = 'DEN' AND is_conflict ORDER BY abs(tmax_diff_c) DESC LIMIT 4)
UNION ALL
(SELECT * EXCLUDE (is_conflict) FROM weather_source_comparison
 WHERE iata_code = 'AUS' AND is_conflict ORDER BY abs(tmin_diff_c) DESC LIMIT 4);

-- name: c_weather_resolution
-- title: Conflict resolution — which source supplied each resolved value in weather_daily
SELECT 'temperature' AS variable, temp_source AS source, count(*) AS airport_days FROM weather_daily GROUP BY ALL
UNION ALL
SELECT 'precipitation', prcp_source, count(*) FROM weather_daily GROUP BY ALL
ORDER BY variable, airport_days DESC;

-- name: c_airline_coverage
-- title: Airline names — BTS marketing carriers vs carriers present in Flight Delay and Causes
SELECT f.airline_code, a.airline_name, a.source AS name_source, count(*) AS flights,
       count(DISTINCT f.operating_airline) AS operating_carriers
FROM flights_clean f
JOIN dim_airline a USING (airline_code)
GROUP BY ALL
ORDER BY flights DESC;

-- name: c_kaggle_linkage_summary
-- title: Record linkage — every Kaggle row is found in the official BTS data
SELECT count(*) AS kaggle_rows,
       count(*) FILTER (WHERE n_candidates = 1) AS unique_match,
       count(*) FILTER (WHERE n_candidates > 1) AS ambiguous_match,
       count(*) FILTER (WHERE n_candidates = 0) AS no_match,
       round(100 * avg((n_candidates > 0)::INT), 3) AS pct_matched
FROM record_linkage_kaggle_bts;

-- name: c_kaggle_coverage_by_status
-- title: Which BTS flights the Kaggle copy kept — by flight status
SELECT flight_status, count(*) AS bts_flights, count(*) FILTER (WHERE in_kaggle) AS in_kaggle,
       round(100 * avg(in_kaggle::INT), 2) AS pct_in_kaggle
FROM flights_clean
GROUP BY ALL
ORDER BY bts_flights DESC;

-- name: c_kaggle_missing_on_time
-- title: The few on-time BTS flights absent from Kaggle — e.g. flights whose ArrDelay is NULL in BTS
SELECT arr_delay_imputed, times_inconsistent, count(*) AS completed_flights_arr_delay_le_0_not_in_kaggle
FROM flights_clean
WHERE flight_status = 'completed' AND arr_delay_min <= 0 AND NOT in_kaggle
GROUP BY ALL;

-- name: c_causes_linkage_summary
-- title: Record linkage — Flight Delay and Causes rows (in-scope origins) matched to BTS on carrier + flight number + date + airports
SELECT count(*) AS causes_rows_in_scope,
       count(*) FILTER (WHERE n_candidates > 0) AS matched,
       round(100 * avg((n_candidates > 0)::INT), 2) AS pct_matched,
       count(*) FILTER (WHERE arr_delay_agrees) AS matched_with_same_arr_delay
FROM record_linkage_causes_bts;

-- name: c_causes_calendar_check
-- title: Why linkage fails — Flight Delay and Causes' DayOfWeek follows the 2008 calendar, not 2019
SELECT month(Date) AS month, count(*) AS rows_,
       round(100 * avg((DayOfWeek = isodow(Date))::INT), 1) AS pct_dow_matches_2019,
       round(100 * avg((DayOfWeek = isodow(make_date(2008, month(Date), day(Date))))::INT), 1) AS pct_dow_matches_2008
FROM raw_flight_causes
GROUP BY 1
ORDER BY 1;

-- name: c_dest_weather_coverage
-- title: Destination weather is only available when the destination is one of the 18 scoped airports
SELECT dest_in_scope, count(*) AS flights, round(100 * count(*) / sum(count(*)) OVER (), 1) AS pct
FROM flight_features
GROUP BY ALL
ORDER BY dest_in_scope DESC;

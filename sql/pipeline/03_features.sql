-- =====================================================================
-- 03_features.sql — FEATURES (gold) layer: one model-ready row per flight
-- Only information known before departure: schedule, route, airline and
-- the day's weather at the origin airport (always) and the destination
-- airport (when it is one of the scoped airports, otherwise NULL).
-- Rows: completed flights (cancelled/diverted ones have no target) whose
-- time columns are consistent. No post-flight / delay-cause columns (leakage).
-- =====================================================================

DROP TABLE IF EXISTS flight_features;

CREATE TABLE flight_features (
  flight_id              BIGINT  PRIMARY KEY REFERENCES flights_clean (flight_id),
  is_delayed             BOOLEAN NOT NULL,      -- target: ArrDelay >= 15 min
  -- calendar / schedule
  year                   INTEGER NOT NULL,
  month                  INTEGER NOT NULL,
  day_of_month           INTEGER NOT NULL,
  day_of_week            INTEGER NOT NULL,
  is_weekend             BOOLEAN NOT NULL,
  crs_dep_hour           INTEGER NOT NULL,
  crs_arr_hour           INTEGER NOT NULL,
  dep_hour_sin           DOUBLE  NOT NULL,      -- cyclic encodings (23 h is next to 0 h)
  dep_hour_cos           DOUBLE  NOT NULL,
  month_sin              DOUBLE  NOT NULL,
  month_cos              DOUBLE  NOT NULL,
  -- route / airline
  airline_code           VARCHAR NOT NULL,
  origin_airport         VARCHAR NOT NULL,
  dest_airport           VARCHAR NOT NULL,
  dest_in_scope          BOOLEAN NOT NULL,
  distance_mi            DOUBLE  NOT NULL,
  crs_elapsed_min        DOUBLE  NOT NULL,
  -- origin weather (flight date)
  origin_tmax_c          DOUBLE,
  origin_tmin_c          DOUBLE,
  origin_tavg_c          DOUBLE,
  origin_temp_range_c    DOUBLE,
  origin_prcp_mm         DOUBLE,
  origin_snow_depth_mm   DOUBLE,
  origin_wind_speed_kmh  DOUBLE,
  origin_pressure_hpa    DOUBLE,
  origin_snow_unknown    BOOLEAN,               -- snow depth was imputed as 0 without evidence
  -- destination weather (flight date; NULL when the destination is not a scoped airport)
  dest_tmax_c            DOUBLE,
  dest_tmin_c            DOUBLE,
  dest_tavg_c            DOUBLE,
  dest_prcp_mm           DOUBLE,
  dest_snow_depth_mm     DOUBLE,
  dest_wind_speed_kmh    DOUBLE,
  dest_pressure_hpa      DOUBLE
);

INSERT INTO flight_features
SELECT f.flight_id,
       f.is_delayed,
       f.year, f.month, f.day_of_month, f.day_of_week,
       f.day_of_week IN (6, 7),
       f.crs_dep_hour, f.crs_arr_hour,
       sin(2 * pi() * f.crs_dep_hour / 24), cos(2 * pi() * f.crs_dep_hour / 24),
       sin(2 * pi() * (f.month - 1) / 12),  cos(2 * pi() * (f.month - 1) / 12),
       f.airline_code, f.origin_airport, f.dest_airport,
       da.in_scope,
       f.distance_mi, f.crs_elapsed_min,
       o.tmax_c, o.tmin_c, o.tavg_c, o.tmax_c - o.tmin_c,
       o.prcp_mm, o.snow_depth_mm, o.wind_speed_kmh, o.pressure_hpa,
       o.snow_depth_method = 'unknown_zero',
       d.tmax_c, d.tmin_c, d.tavg_c, d.prcp_mm, d.snow_depth_mm, d.wind_speed_kmh, d.pressure_hpa
FROM flights_clean f
JOIN dim_airport da         ON da.iata_code = f.dest_airport
JOIN weather_daily o        ON o.iata_code = f.origin_airport AND o.date = f.flight_date
LEFT JOIN weather_daily d   ON d.iata_code = f.dest_airport   AND d.date = f.flight_date
WHERE f.flight_status = 'completed'
  AND NOT f.times_inconsistent;   -- target unreliable for these rows (see 02_clean.sql)

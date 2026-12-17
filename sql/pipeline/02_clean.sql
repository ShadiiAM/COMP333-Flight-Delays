-- =====================================================================
-- 02_clean.sql — CLEAN (silver) layer: integration + preparation
-- Dimensions with PK/FK constraints (DataGrip draws the ERD from them),
-- airport-level daily weather resolved from two sources, cleaned BTS
-- flights, and record linkage of the two secondary flight sources.
-- Re-runnable on its own: uv run python scripts/build_db.py --from clean
-- =====================================================================

-- Drop in reverse FK-dependency order so the stage can be rebuilt.
DROP TABLE IF EXISTS flight_features;
DROP TABLE IF EXISTS record_linkage_causes_bts;
DROP TABLE IF EXISTS flights_clean;
DROP TABLE IF EXISTS record_linkage_kaggle_bts;
DROP TABLE IF EXISTS weather_source_comparison;
DROP TABLE IF EXISTS weather_daily;
DROP TABLE IF EXISTS dim_airport;
DROP TABLE IF EXISTS dim_city;
DROP TABLE IF EXISTS dim_weather_station;
DROP TABLE IF EXISTS dim_airline;

-- Great-circle distance between two lat/lon points.
CREATE OR REPLACE MACRO haversine_km(lat1, lon1, lat2, lon2) AS
  6371 * 2 * asin(sqrt(
      pow(sin(radians(lat2 - lat1) / 2), 2)
    + cos(radians(lat1)) * cos(radians(lat2)) * pow(sin(radians(lon2 - lon1) / 2), 2)));

-- ---------- Airports in the flights (BTS IATA code → OurAirports) -----
-- Every airport that appears as origin or destination. BTS gives the city
-- per airport (Origin → OriginCityName holds), OurAirports gives the name
-- and coordinates (joined on the IATA code, unique in OurAirports).
CREATE OR REPLACE TEMP TABLE tmp_airport AS
WITH ap AS (
  SELECT Origin AS iata_code, OriginAirportID AS bts_airport_id, OriginCityName AS city_key FROM raw_bts_flights
  UNION ALL
  SELECT Dest, DestAirportID, DestCityName FROM raw_bts_flights
)
SELECT iata_code, any_value(bts_airport_id) AS bts_airport_id, any_value(city_key) AS city_key,
       iata_code IN (SELECT Origin FROM raw_bts_flights) AS in_scope
FROM ap
GROUP BY iata_code;

-- Scoped (origin) airports → nearest GHCN airport station (USW…) with
-- >= 1300 of the 1461 days observed, by haversine distance from the
-- airport's own coordinates (city-centre coordinates pick wrong stations).
CREATE OR REPLACE TEMP TABLE tmp_airport_station AS
SELECT t.iata_code,
       arg_min(s.station_id, haversine_km(a.latitude_deg, a.longitude_deg, s.latitude, s.longitude)) AS ghcn_station_id,
       min(haversine_km(a.latitude_deg, a.longitude_deg, s.latitude, s.longitude))                  AS station_distance_km
FROM tmp_airport t
JOIN raw_airports a USING (iata_code)
CROSS JOIN raw_ghcn_stations s
WHERE t.in_scope AND s.n_days >= 1300
GROUP BY t.iata_code;

-- ---------- dim_weather_station: GHCN airport stations + Meteostat stations
CREATE TABLE dim_weather_station (
  station_id  VARCHAR PRIMARY KEY,
  source      VARCHAR NOT NULL,          -- 'GHCN-Daily' | 'Meteostat'
  latitude    DOUBLE  NOT NULL,
  longitude   DOUBLE  NOT NULL,
  elevation_m DOUBLE
);

INSERT INTO dim_weather_station
SELECT station_id, 'GHCN-Daily', latitude, longitude, elevation_m
FROM raw_ghcn_stations
WHERE station_id IN (SELECT ghcn_station_id FROM tmp_airport_station)
UNION ALL
SELECT station_id, 'Meteostat', latitude, longitude, NULL
FROM raw_meteostat_cities;

-- ---------- dim_city: every BTS city name in the scoped flights -------
-- The state is taken from the city key's suffix ("Washington, DC"), NOT
-- from BTS's OriginState column: that column is where the airport is
-- (DCA and IAD → VA, CVG → KY), while the city name is the market city.
-- Meteostat stores the full state name, so the suffix is mapped through
-- ref_state and cities are matched on (city name, state name) — matching
-- on the name alone would join homonyms such as Springfield IL/MO.
CREATE TABLE dim_city (
  city_key             VARCHAR PRIMARY KEY,   -- "Atlanta, GA"
  city_name            VARCHAR NOT NULL,
  state_abbr           VARCHAR NOT NULL,
  state_name           VARCHAR,
  in_scope             BOOLEAN NOT NULL,      -- one of the 15 origin cities
  meteostat_station_id VARCHAR REFERENCES dim_weather_station (station_id)
);

INSERT INTO dim_city
WITH cities AS (
  SELECT OriginCityName AS city_key FROM raw_bts_flights
  UNION
  SELECT DestCityName FROM raw_bts_flights
),
parsed AS (
  SELECT city_key,
         regexp_extract(city_key, '^(.*), ([A-Z]{2})$', 1) AS city_name,
         regexp_extract(city_key, '^(.*), ([A-Z]{2})$', 2) AS state_abbr
  FROM cities
)
SELECT p.city_key, p.city_name, p.state_abbr, s.state_name,
       p.city_key IN (SELECT city_key FROM ref_scope_city),
       m.station_id
FROM parsed p
LEFT JOIN ref_state s USING (state_abbr)
LEFT JOIN raw_meteostat_cities m ON m.city_name = p.city_name AND m.state = s.state_name;

-- ---------- dim_airport -------------------------------------------------
CREATE TABLE dim_airport (
  iata_code           VARCHAR PRIMARY KEY,
  bts_airport_id      BIGINT  NOT NULL,
  airport_name        VARCHAR,                -- NULL when OurAirports has no such IATA code
  city_key            VARCHAR NOT NULL REFERENCES dim_city (city_key),
  latitude            DOUBLE,
  longitude           DOUBLE,
  elevation_ft        DOUBLE,
  in_scope            BOOLEAN NOT NULL,       -- departure airport of a scoped city
  ghcn_station_id     VARCHAR REFERENCES dim_weather_station (station_id),   -- scoped airports only
  station_distance_km DOUBLE
);

INSERT INTO dim_airport
SELECT t.iata_code, t.bts_airport_id, a.name, t.city_key,
       a.latitude_deg, a.longitude_deg, a.elevation_ft::DOUBLE, t.in_scope,
       s.ghcn_station_id, round(s.station_distance_km, 2)
FROM tmp_airport t
LEFT JOIN raw_airports a USING (iata_code)
LEFT JOIN tmp_airport_station s USING (iata_code);

-- ---------- dim_airline -------------------------------------------------
-- BTS gives marketing-carrier codes only. Names come from Flight Delay and
-- Causes; Spirit, Allegiant and Virgin America are missing there and are
-- added manually.
CREATE TABLE dim_airline (
  airline_code VARCHAR PRIMARY KEY,
  airline_name VARCHAR NOT NULL,
  source       VARCHAR NOT NULL
);

INSERT INTO dim_airline
SELECT UniqueCarrier, any_value(Airline), 'Flight Delay and Causes'
FROM raw_flight_causes
GROUP BY UniqueCarrier
UNION ALL
SELECT code, name, 'manual'
FROM (VALUES ('NK', 'Spirit Air Lines'), ('G4', 'Allegiant Air'), ('VX', 'Virgin America')) t(code, name)
WHERE code NOT IN (SELECT UniqueCarrier FROM raw_flight_causes);

-- ---------- Weather: per-source daily values per scoped airport -------
-- Date spine: every scoped airport × every day, so gaps become explicit NULLs.
CREATE OR REPLACE TEMP TABLE tmp_spine AS
SELECT a.iata_code, a.city_key, d::DATE AS date
FROM dim_airport a,
     generate_series(DATE '2018-01-01', DATE '2021-12-31', INTERVAL 1 DAY) t(d)
WHERE a.in_scope;

-- GHCN: tenths → °C / mm; physically impossible values → NULL.
CREATE OR REPLACE TEMP TABLE tmp_ghcn_airport AS
SELECT a.iata_code, g.DATE AS date,
       CASE WHEN g.TMAX / 10.0 BETWEEN -60 AND 60 THEN g.TMAX / 10.0 END AS tmax_c,
       CASE WHEN g.TMIN / 10.0 BETWEEN -60 AND 60 THEN g.TMIN / 10.0 END AS tmin_c,
       CASE WHEN g.PRCP / 10.0 BETWEEN 0 AND 500 THEN g.PRCP / 10.0 END AS prcp_mm
FROM raw_ghcn_daily g
JOIN dim_airport a ON a.ghcn_station_id = g.ID;

-- Meteostat (city level, shared by a city's airports): same plausibility
-- ranges; gust (100% NULL) and sunshine (99.9% NULL) are dropped.
CREATE OR REPLACE TEMP TABLE tmp_meteo_city AS
SELECT c.city_key, d.date::DATE AS date,
       CASE WHEN d.avg_temp_c BETWEEN -60 AND 60 THEN d.avg_temp_c END                         AS tavg_c,
       CASE WHEN d.max_temp_c BETWEEN -60 AND 60 THEN d.max_temp_c END                         AS tmax_c,
       CASE WHEN d.min_temp_c BETWEEN -60 AND 60 THEN d.min_temp_c END                         AS tmin_c,
       CASE WHEN d.precipitation_mm BETWEEN 0 AND 500 THEN d.precipitation_mm END              AS prcp_mm,
       CASE WHEN d.snow_depth_mm BETWEEN 0 AND 5000 THEN d.snow_depth_mm END                   AS snow_depth_mm,
       CASE WHEN d.avg_wind_speed_kmh BETWEEN 0 AND 250 THEN d.avg_wind_speed_kmh END          AS wind_speed_kmh,
       CASE WHEN d.avg_wind_dir_deg BETWEEN 0 AND 360 THEN d.avg_wind_dir_deg END              AS wind_dir_deg,
       CASE WHEN d.avg_sea_level_pres_hpa BETWEEN 870 AND 1085 THEN d.avg_sea_level_pres_hpa END AS pressure_hpa
FROM raw_meteostat_daily d
JOIN dim_city c ON c.meteostat_station_id = d.station_id
WHERE c.in_scope;

-- ---------- weather_source_comparison: both sources side by side -------
-- Used for Section C (conflicting values between sources).
CREATE TABLE weather_source_comparison AS
SELECT s.iata_code, s.city_key, s.date,
       g.tmax_c AS ghcn_tmax_c,  m.tmax_c AS meteo_tmax_c,  round(g.tmax_c - m.tmax_c, 1)  AS tmax_diff_c,
       g.tmin_c AS ghcn_tmin_c,  m.tmin_c AS meteo_tmin_c,  round(g.tmin_c - m.tmin_c, 1)  AS tmin_diff_c,
       g.prcp_mm AS ghcn_prcp_mm, m.prcp_mm AS meteo_prcp_mm, round(g.prcp_mm - m.prcp_mm, 1) AS prcp_diff_mm,
       abs(g.tmax_c - m.tmax_c) > 5 OR abs(g.tmin_c - m.tmin_c) > 5 OR abs(g.prcp_mm - m.prcp_mm) > 10 AS is_conflict
FROM tmp_spine s
LEFT JOIN tmp_ghcn_airport g USING (iata_code, date)
LEFT JOIN tmp_meteo_city m USING (city_key, date);

-- ---------- weather_daily: one resolved row per scoped airport per day --
-- Conflict resolution: temperature & precipitation from the GHCN airport
-- station (measured at the airport), falling back to Meteostat; wind,
-- pressure and snow depth only exist in Meteostat.
-- Null handling:
--   precipitation missing in both sources → airport's median for that month.
--   wind speed / pressure: average of the nearest observed values before and
--     after the gap if both are within 3 days ('interpolated'), otherwise the
--     airport's mean for that calendar month ('city_month_mean').
--   snow depth: observed value; NULL on a day with tmin > 0 °C → 0
--     ('warm_day_zero'); remaining NULLs → 0 and flagged ('unknown_zero').
CREATE OR REPLACE TEMP TABLE tmp_weather_merged AS
SELECT s.iata_code, s.date,
       coalesce(g.tmax_c, m.tmax_c)  AS tmax_c,
       coalesce(g.tmin_c, m.tmin_c)  AS tmin_c,
       coalesce(m.tavg_c, (coalesce(g.tmax_c, m.tmax_c) + coalesce(g.tmin_c, m.tmin_c)) / 2) AS tavg_c,
       coalesce(g.prcp_mm, m.prcp_mm) AS prcp_mm,
       m.snow_depth_mm, m.wind_speed_kmh, m.wind_dir_deg, m.pressure_hpa,
       CASE WHEN g.tmax_c IS NOT NULL THEN 'GHCN' WHEN m.tmax_c IS NOT NULL THEN 'Meteostat' END  AS temp_source,
       CASE WHEN g.prcp_mm IS NOT NULL THEN 'GHCN' WHEN m.prcp_mm IS NOT NULL THEN 'Meteostat' END AS prcp_source
FROM tmp_spine s
LEFT JOIN tmp_ghcn_airport g USING (iata_code, date)
LEFT JOIN tmp_meteo_city m USING (city_key, date);

CREATE TABLE weather_daily (
  iata_code         VARCHAR NOT NULL REFERENCES dim_airport (iata_code),
  date              DATE    NOT NULL,
  tmax_c            DOUBLE,
  tmin_c            DOUBLE,
  tavg_c            DOUBLE,
  prcp_mm           DOUBLE,
  snow_depth_mm     DOUBLE,
  wind_speed_kmh    DOUBLE,
  wind_dir_deg      DOUBLE,      -- left NULL where missing (not used as a feature)
  pressure_hpa      DOUBLE,
  temp_source       VARCHAR,
  prcp_source       VARCHAR,
  snow_depth_method VARCHAR,
  wind_speed_method VARCHAR,
  pressure_method   VARCHAR,
  PRIMARY KEY (iata_code, date)
);

INSERT INTO weather_daily
WITH w AS (
  SELECT *,
         last_value(wind_speed_kmh IGNORE NULLS) OVER prev                                 AS ws_prev,
         last_value(CASE WHEN wind_speed_kmh IS NOT NULL THEN date END IGNORE NULLS) OVER prev AS ws_prev_date,
         first_value(wind_speed_kmh IGNORE NULLS) OVER nxt                                 AS ws_next,
         first_value(CASE WHEN wind_speed_kmh IS NOT NULL THEN date END IGNORE NULLS) OVER nxt AS ws_next_date,
         last_value(pressure_hpa IGNORE NULLS) OVER prev                                   AS p_prev,
         last_value(CASE WHEN pressure_hpa IS NOT NULL THEN date END IGNORE NULLS) OVER prev   AS p_prev_date,
         first_value(pressure_hpa IGNORE NULLS) OVER nxt                                   AS p_next,
         first_value(CASE WHEN pressure_hpa IS NOT NULL THEN date END IGNORE NULLS) OVER nxt   AS p_next_date,
         median(prcp_mm)     OVER (PARTITION BY iata_code, month(date))                    AS prcp_clim,
         avg(wind_speed_kmh) OVER (PARTITION BY iata_code, month(date))                    AS ws_clim,
         avg(pressure_hpa)   OVER (PARTITION BY iata_code, month(date))                    AS p_clim
  FROM tmp_weather_merged
  WINDOW prev AS (PARTITION BY iata_code ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
         nxt  AS (PARTITION BY iata_code ORDER BY date ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING)
),
r AS (
  SELECT *,
         ws_prev IS NOT NULL AND ws_next IS NOT NULL
           AND date_diff('day', ws_prev_date, date) <= 3 AND date_diff('day', date, ws_next_date) <= 3 AS ws_short_gap,
         p_prev IS NOT NULL AND p_next IS NOT NULL
           AND date_diff('day', p_prev_date, date) <= 3 AND date_diff('day', date, p_next_date) <= 3   AS p_short_gap
  FROM w
)
SELECT iata_code, date, tmax_c, tmin_c, tavg_c,
       coalesce(prcp_mm, prcp_clim),
       coalesce(snow_depth_mm, 0),
       CASE WHEN wind_speed_kmh IS NOT NULL THEN wind_speed_kmh
            WHEN ws_short_gap THEN round((ws_prev + ws_next) / 2, 1)
            ELSE round(ws_clim, 1) END,
       wind_dir_deg,
       CASE WHEN pressure_hpa IS NOT NULL THEN pressure_hpa
            WHEN p_short_gap THEN round((p_prev + p_next) / 2, 1)
            ELSE round(p_clim, 1) END,
       temp_source, coalesce(prcp_source, 'city_month_median'),
       CASE WHEN snow_depth_mm IS NOT NULL THEN 'observed'
            WHEN tmin_c > 0 THEN 'warm_day_zero'
            ELSE 'unknown_zero' END,
       CASE WHEN wind_speed_kmh IS NOT NULL THEN 'observed'
            WHEN ws_short_gap THEN 'interpolated'
            ELSE 'city_month_mean' END,
       CASE WHEN pressure_hpa IS NOT NULL THEN 'observed'
            WHEN p_short_gap THEN 'interpolated'
            ELSE 'city_month_mean' END
FROM r;

-- ---------- record_linkage_kaggle_bts -----------------------------------
-- Links every Kaggle row to the official BTS record. The Kaggle file has no
-- flight number, so the match key is date + airline + origin/destination
-- city + scheduled times + departure and arrival delay. BTS stores HHMM
-- as zero-padded text ('0005'), Kaggle as an integer (5).
CREATE TABLE record_linkage_kaggle_bts AS
SELECT k.kaggle_flight_id,
       count(b.bts_flight_id) AS n_candidates,
       min(b.bts_flight_id)   AS bts_flight_id
FROM raw_kaggle_flights k
LEFT JOIN raw_bts_flights b
  ON b.FlightDate = k.FlightDate::DATE
 AND b.Marketing_Airline_Network = k.Marketing_Airline_Network
 AND b.OriginCityName = k.OriginCityName
 AND b.DestCityName = k.DestCityName
 AND b.CRSDepTime::INTEGER = k.CRSDepTime
 AND b.CRSArrTime::INTEGER = k.CRSArrTime
 AND b.DepDelay = k.DepDelay
 AND b.ArrDelay = k.ArrDelay
GROUP BY k.kaggle_flight_id;

-- ---------- flights_clean ----------------------------------------------
-- Transformations: HHMM text ('0005') → hour/minute (2400 = midnight → 0);
-- flight_status from Cancelled/Diverted; target is_delayed = ArrDelay >= 15
-- for completed flights only (NULL when cancelled or diverted).
-- Origin/destination are airports; their city comes from dim_airport
-- (Origin → OriginCityName is a functional dependency).
-- ArrDelayMinutes / DepDelayMinutes / ArrDel15 are not kept: fully
-- determined by ArrDelay / DepDelay (derived functional dependencies).
-- Delay-cause columns are NULL in BTS for on-time flights ("not
-- applicable") → 0 for completed flights.
-- A few completed flights have all actual times but a NULL ArrDelay (and
-- ArrDel15): imputed from the time arithmetic
--   ArrDelay = DepDelay + ActualElapsedTime − CRSElapsedTime  (arr_delay_imputed).
-- Time columns of completed flights must satisfy
--   ArrDelay − DepDelay = ActualElapsedTime − CRSElapsedTime   (time_gap = 0)
--   * |time_gap| = 1440 exactly: CRSElapsedTime is off by one day → repaired
--     from the dependency ('fd_repair').
--   * CRSElapsedTime <= 0 is impossible → route median ('route_median').
--   * any other violation: the schedule fields contradict each other and the
--     target can't be trusted → times_inconsistent = true (kept here,
--     excluded from flight_features).
-- Extreme delays are kept (they are real) but flagged.
CREATE TABLE flights_clean (
  flight_id               BIGINT  PRIMARY KEY,
  flight_date             DATE    NOT NULL,
  year                    INTEGER NOT NULL,
  month                   INTEGER NOT NULL,
  day_of_month            INTEGER NOT NULL,
  day_of_week             INTEGER NOT NULL,      -- ISO: 1 = Monday … 7 = Sunday
  airline_code            VARCHAR NOT NULL REFERENCES dim_airline (airline_code),
  operating_airline       VARCHAR NOT NULL,      -- regional partner that flew it (e.g. OO, YX, 9E)
  flight_number           INTEGER NOT NULL,
  tail_number             VARCHAR,
  origin_airport          VARCHAR NOT NULL REFERENCES dim_airport (iata_code),
  dest_airport            VARCHAR NOT NULL REFERENCES dim_airport (iata_code),
  crs_dep_hhmm            INTEGER NOT NULL,
  crs_arr_hhmm            INTEGER NOT NULL,
  crs_dep_hour            INTEGER NOT NULL,
  crs_dep_minute          INTEGER NOT NULL,
  crs_arr_hour            INTEGER NOT NULL,
  crs_arr_minute          INTEGER NOT NULL,
  distance_mi             DOUBLE  NOT NULL,
  distance_group          INTEGER NOT NULL,
  crs_elapsed_min         DOUBLE  NOT NULL,
  crs_elapsed_method      VARCHAR NOT NULL,      -- 'observed' | 'fd_repair' | 'route_median'
  flight_status           VARCHAR NOT NULL,      -- 'completed' | 'cancelled' | 'diverted'
  cancellation_code       VARCHAR,               -- A carrier, B weather, C NAS, D security
  -- post-flight (leakage) columns; NULL when the flight did not operate
  dep_time_hhmm           INTEGER,
  dep_delay_min           DOUBLE,
  taxi_out_min            DOUBLE,
  wheels_off_hhmm         INTEGER,
  wheels_on_hhmm          INTEGER,
  taxi_in_min             DOUBLE,
  arr_time_hhmm           INTEGER,
  actual_elapsed_min      DOUBLE,
  air_time_min            DOUBLE,
  carrier_delay_min       DOUBLE,
  weather_delay_min       DOUBLE,
  nas_delay_min           DOUBLE,
  security_delay_min      DOUBLE,
  late_aircraft_delay_min DOUBLE,
  -- target
  arr_delay_min           DOUBLE,                -- NULL unless completed
  is_delayed              BOOLEAN,               -- NULL unless completed
  arr_delay_imputed       BOOLEAN NOT NULL,      -- ArrDelay missing in BTS, derived from the time arithmetic
  arr_delay_extreme       BOOLEAN NOT NULL,      -- > 24 h late or > 2 h early
  times_inconsistent      BOOLEAN NOT NULL,      -- completed, but time columns contradictory or missing (not repairable)
  in_kaggle               BOOLEAN NOT NULL,      -- present in the Kaggle copy (record linkage)
  FOREIGN KEY (origin_airport, flight_date) REFERENCES weather_daily (iata_code, date)
);

INSERT INTO flights_clean
WITH route_median AS (
  SELECT Origin, Dest, median(CRSElapsedTime) AS crs_elapsed_median
  FROM raw_bts_flights
  WHERE CRSElapsedTime > 0
  GROUP BY ALL
),
f0 AS (
  SELECT *,
         CASE WHEN Cancelled = 1 THEN 'cancelled' WHEN Diverted = 1 THEN 'diverted' ELSE 'completed' END AS status,
         CRSDepTime::INTEGER AS dep_hhmm,
         CRSArrTime::INTEGER AS arr_hhmm
  FROM raw_bts_flights
),
f AS (
  SELECT *,
         CASE WHEN status = 'completed'
              THEN coalesce(ArrDelay, DepDelay + ActualElapsedTime - CRSElapsedTime) END AS arr_delay,
         status = 'completed' AND ArrDelay IS NULL AS arr_delay_imputed,
         (coalesce(ArrDelay, DepDelay + ActualElapsedTime - CRSElapsedTime) - DepDelay)
           - (ActualElapsedTime - CRSElapsedTime) AS time_gap
  FROM f0
)
SELECT f.bts_flight_id,
       f.FlightDate,
       f.Year, f.Month, f.DayofMonth, f.DayOfWeek,
       f.Marketing_Airline_Network, f.Operating_Airline,
       f.Flight_Number_Marketing_Airline, f.Tail_Number,
       f.Origin, f.Dest,
       f.dep_hhmm, f.arr_hhmm,
       (f.dep_hhmm % 2400) // 100, f.dep_hhmm % 100,
       (f.arr_hhmm % 2400) // 100, f.arr_hhmm % 100,
       f.Distance, f.DistanceGroup,
       CASE WHEN f.CRSElapsedTime IS NULL OR f.CRSElapsedTime <= 0 THEN r.crs_elapsed_median
            WHEN f.status = 'completed' AND abs(abs(f.time_gap) - 1440) < 0.5
              THEN f.ActualElapsedTime - (f.arr_delay - f.DepDelay)
            ELSE f.CRSElapsedTime END,
       CASE WHEN f.CRSElapsedTime IS NULL OR f.CRSElapsedTime <= 0 THEN 'route_median'
            WHEN f.status = 'completed' AND abs(abs(f.time_gap) - 1440) < 0.5 THEN 'fd_repair'
            ELSE 'observed' END,
       f.status,
       f.CancellationCode,
       f.DepTime::INTEGER, f.DepDelay, f.TaxiOut, f.WheelsOff::INTEGER, f.WheelsOn::INTEGER,
       f.TaxiIn, f.ArrTime::INTEGER, f.ActualElapsedTime, f.AirTime,
       CASE WHEN f.status = 'completed' THEN coalesce(f.CarrierDelay, 0) END,
       CASE WHEN f.status = 'completed' THEN coalesce(f.WeatherDelay, 0) END,
       CASE WHEN f.status = 'completed' THEN coalesce(f.NASDelay, 0) END,
       CASE WHEN f.status = 'completed' THEN coalesce(f.SecurityDelay, 0) END,
       CASE WHEN f.status = 'completed' THEN coalesce(f.LateAircraftDelay, 0) END,
       f.arr_delay,
       f.arr_delay >= 15,
       f.arr_delay_imputed,
       coalesce(f.arr_delay > 1440 OR f.arr_delay < -120, false),
       f.status = 'completed'
         AND (f.arr_delay IS NULL   -- DepDelay and ArrDelay both missing: target unknown
              OR coalesce(abs(f.time_gap) > 0.5 AND NOT abs(abs(f.time_gap) - 1440) < 0.5, false)),
       f.bts_flight_id IN (SELECT bts_flight_id FROM record_linkage_kaggle_bts WHERE bts_flight_id IS NOT NULL)
FROM f
LEFT JOIN route_median r USING (Origin, Dest);

-- ---------- record_linkage_causes_bts -----------------------------------
-- Links Flight Delay and Causes to the official BTS records on operating
-- carrier + flight number + date + airports (in-scope origins only).
-- Result: almost nothing matches — its DayOfWeek follows the 2008 calendar
-- (not 2019) from March on, i.e. the source is 2008 data relabelled as
-- 2019, so it is only used as an airline-name lookup.
CREATE TABLE record_linkage_causes_bts AS
WITH c AS (
  SELECT row_number() OVER () AS causes_row_id, *
  FROM raw_flight_causes
  WHERE Origin IN (SELECT iata_code FROM dim_airport WHERE in_scope)
)
SELECT c.causes_row_id, c.Date AS flight_date, c.UniqueCarrier, c.FlightNum, c.Origin, c.Dest, c.ArrDelay,
       count(b.bts_flight_id) AS n_candidates,
       min(b.bts_flight_id)   AS bts_flight_id,
       coalesce(bool_or(b.ArrDelay = c.ArrDelay), false) AS arr_delay_agrees
FROM c
LEFT JOIN raw_bts_flights b
  ON b.FlightDate = c.Date
 AND b.Operating_Airline = c.UniqueCarrier
 AND b.Flight_Number_Operating_Airline = c.FlightNum
 AND b.Origin = c.Origin
 AND b.Dest = c.Dest
GROUP BY ALL;

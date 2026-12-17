-- =====================================================================
-- 01_raw.sql — reference tables + RAW (bronze) layer
-- Loads each source as-is, only filtered to the project scope
-- (2018-01-01 → 2021-12-31, flights departing the 15 scoped cities).
-- Paths are relative to the project root.
-- Run via: uv run python scripts/build_db.py
-- =====================================================================

-- ---------- Reference tables ----------------------------------------

CREATE TABLE ref_state AS
SELECT * FROM (VALUES
  ('Alabama','AL'),('Alaska','AK'),('Arizona','AZ'),('Arkansas','AR'),('California','CA'),
  ('Colorado','CO'),('Connecticut','CT'),('Delaware','DE'),('District of Columbia','DC'),
  ('Florida','FL'),('Georgia','GA'),('Hawaii','HI'),('Idaho','ID'),('Illinois','IL'),
  ('Indiana','IN'),('Iowa','IA'),('Kansas','KS'),('Kentucky','KY'),('Louisiana','LA'),
  ('Maine','ME'),('Maryland','MD'),('Massachusetts','MA'),('Michigan','MI'),('Minnesota','MN'),
  ('Mississippi','MS'),('Missouri','MO'),('Montana','MT'),('Nebraska','NE'),('Nevada','NV'),
  ('New Hampshire','NH'),('New Jersey','NJ'),('New Mexico','NM'),('New York','NY'),
  ('North Carolina','NC'),('North Dakota','ND'),('Ohio','OH'),('Oklahoma','OK'),('Oregon','OR'),
  ('Pennsylvania','PA'),('Rhode Island','RI'),('South Carolina','SC'),('South Dakota','SD'),
  ('Tennessee','TN'),('Texas','TX'),('Utah','UT'),('Vermont','VT'),('Virginia','VA'),
  ('Washington','WA'),('West Virginia','WV'),('Wisconsin','WI'),('Wyoming','WY'),
  -- territories reached by US domestic flights
  ('Puerto Rico','PR'),('U.S. Virgin Islands','VI'),('Guam','GU'),
  ('U.S. Pacific Trust Territories and Possessions','TT')
) t(state_name, state_abbr);

-- The 15 scoped origin cities (highest flight volume among cities covered by
-- both Meteostat and GHCN). Keys use the BTS "City, ST" format.
CREATE TABLE ref_scope_city AS
SELECT city_name || ', ' || state_abbr AS city_key, city_name, state_abbr
FROM (VALUES
  ('Atlanta','GA'),('Denver','CO'),('Washington','DC'),('Phoenix','AZ'),('Boston','MA'),
  ('Salt Lake City','UT'),('Nashville','TN'),('Austin','TX'),('Sacramento','CA'),
  ('Honolulu','HI'),('Indianapolis','IN'),('Columbus','OH'),('Hartford','CT'),
  ('Boise','ID'),('Richmond','VA')
) t(city_name, state_abbr);

-- ---------- RAW: flights — BTS TranStats (official, all flights) -----
-- Marketing Carrier On-Time Performance, 48 monthly files. Every column is
-- kept except the per-diversion detail blocks Div2..Div5 (almost always
-- empty) and the empty trailing column produced by a trailing comma.
-- bts_flight_id is a deterministic surrogate key.
CREATE TABLE raw_bts_flights AS
SELECT row_number() OVER (ORDER BY FlightDate, Origin, Marketing_Airline_Network,
                                   Flight_Number_Marketing_Airline, CRSDepTime, Dest) AS bts_flight_id,
       *
FROM (
  SELECT COLUMNS(lambda c: NOT regexp_matches(c, '^(Div[2-5].*|column[0-9]+)$'))
  FROM read_parquet('data/raw/bts_ontime/bts_*.parquet', union_by_name = true)
)
WHERE FlightDate BETWEEN DATE '2018-01-01' AND DATE '2021-12-31'
  AND OriginCityName IN (SELECT city_key FROM ref_scope_city);

-- ---------- RAW: flights — Kaggle "Flight Delay" (BTS subset) --------
-- Kept to document how it differs from the official data (record linkage).
-- __index_level_0__ is a leftover pandas index and is NOT unique, so a
-- deterministic surrogate key is generated instead.
CREATE TABLE raw_kaggle_flights AS
SELECT
  row_number() OVER (ORDER BY FlightDate, OriginCityName, Marketing_Airline_Network,
                              CRSDepTime, DestCityName, CRSArrTime, ArrDelay) AS kaggle_flight_id,
  * EXCLUDE (__index_level_0__)
FROM read_parquet('data/raw/flight_delay/Flight_Delay.parquet')
WHERE FlightDate BETWEEN '2018-01-01' AND '2021-12-31'
  AND OriginCityName IN (SELECT city_key FROM ref_scope_city);

-- ---------- RAW: Meteostat (Global Daily Climate) -------------------
CREATE TABLE raw_meteostat_cities AS
SELECT * FROM read_csv_auto('data/raw/global_daily_climate/cities.csv')
WHERE iso2 = 'US';

CREATE TABLE raw_meteostat_daily AS
SELECT * EXCLUDE (__index_level_0__)
FROM read_parquet('data/raw/global_daily_climate/daily_weather.parquet')
WHERE station_id IN (SELECT station_id FROM raw_meteostat_cities)
  AND date BETWEEN TIMESTAMP '2018-01-01' AND TIMESTAMP '2021-12-31';

-- ---------- RAW: GHCN-Daily US (NOAA via Kaggle) --------------------
-- One pass over the 8.4 GB CSV: keep only airport (USW) stations in scope
-- dates. Values stay in GHCN units (tenths of °C / tenths of mm).
CREATE TABLE raw_ghcn_daily AS
SELECT *
FROM read_csv('data/raw/weather_us/Weather Data (US).csv', header = true,
  columns = {'ID': 'VARCHAR', 'DATE': 'DATE', 'TMAX': 'INTEGER', 'TMIN': 'INTEGER',
             'EVAP': 'INTEGER', 'PRCP': 'INTEGER', 'Latitude': 'DOUBLE',
             'Longitude': 'DOUBLE', 'Elevation': 'DOUBLE'})
WHERE ID LIKE 'USW%'
  AND DATE BETWEEN DATE '2018-01-01' AND DATE '2021-12-31';

CREATE TABLE raw_ghcn_stations AS
SELECT ID AS station_id,
       any_value(Latitude)  AS latitude,
       any_value(Longitude) AS longitude,
       any_value(Elevation) AS elevation_m,
       count(*)    AS n_days,
       count(TMAX) AS n_tmax,
       count(TMIN) AS n_tmin,
       count(PRCP) AS n_prcp
FROM raw_ghcn_daily
GROUP BY ID;

-- ---------- RAW: OurAirports ----------------------------------------
-- All airports with an IATA code (flights also reach PR, VI, GU, ...).
CREATE TABLE raw_airports AS
SELECT * FROM read_csv_auto('data/raw/ourairports/airports.csv')
WHERE iata_code IS NOT NULL;

-- ---------- RAW: Flight Delay and Causes (Kaggle) -------------------
CREATE TABLE raw_flight_causes AS
SELECT * FROM read_csv_auto('data/raw/flight_delay_causes/Flight_delay.csv');

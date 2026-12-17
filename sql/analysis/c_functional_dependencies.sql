-- =====================================================================
-- Section C — functional dependencies (run against data/processed/flights.duckdb)
-- An FD X → Y holds when every X value maps to exactly one Y value; the
-- check groups by X and counts groups with more than one distinct Y.
-- Automatic discovery with Desbordante (HyFD) is done in scripts/run_analysis.py.
-- Output: report/analysis/c_functional_dependencies.md
-- =====================================================================

-- name: c_fd_summary
-- title: Candidate functional dependencies verified on the full scoped data
SELECT *, violating_lhs_values = 0 AS holds
FROM (
  SELECT 'raw_bts_flights' AS table_name, 'FlightDate → Year, Month, DayofMonth, DayOfWeek' AS fd,
         count(*) AS lhs_values, count(*) FILTER (WHERE n > 1) AS violating_lhs_values
  FROM (SELECT FlightDate, count(DISTINCT (Year, Month, DayofMonth, DayOfWeek)) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'Origin → OriginCityName', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Origin, count(DISTINCT OriginCityName) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'Origin → OriginAirportID', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Origin, count(DISTINCT OriginAirportID) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', '(Origin, Dest) → Distance', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Origin, Dest, count(DISTINCT Distance) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'Distance → DistanceGroup', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Distance, count(DISTINCT DistanceGroup) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'ArrDelay → ArrDelayMinutes, ArrDel15', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT ArrDelay, count(DISTINCT (ArrDelayMinutes, ArrDel15)) n FROM raw_bts_flights WHERE ArrDelay IS NOT NULL GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'DepDelay → DepDelayMinutes, DepDel15', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT DepDelay, count(DISTINCT (DepDelayMinutes, DepDel15)) n FROM raw_bts_flights WHERE DepDelay IS NOT NULL GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', 'OriginCityName → OriginState', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT OriginCityName, count(DISTINCT OriginState) n FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_bts_flights', '(FlightDate, Airline, FlightNumber, Origin, Dest) → row (near-key)', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT FlightDate, Marketing_Airline_Network, Flight_Number_Marketing_Airline, Origin, Dest, count(*) n
        FROM raw_bts_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_kaggle_flights', '(OriginCityName, DestCityName) → Distance', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT OriginCityName, DestCityName, count(DISTINCT Distance) n FROM raw_kaggle_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_kaggle_flights', '(FlightDate, Airline, Origin, Dest, CRSDepTime) → CRSArrTime', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT FlightDate, Marketing_Airline_Network, OriginCityName, DestCityName, CRSDepTime,
               count(DISTINCT CRSArrTime) n FROM raw_kaggle_flights GROUP BY ALL)
  UNION ALL
  SELECT 'raw_flight_causes', 'UniqueCarrier → Airline', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT UniqueCarrier, count(DISTINCT Airline) n FROM raw_flight_causes GROUP BY ALL)
  UNION ALL
  SELECT 'raw_flight_causes', 'TailNum → UniqueCarrier', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT TailNum, count(DISTINCT UniqueCarrier) n FROM raw_flight_causes GROUP BY ALL)
  UNION ALL
  SELECT 'raw_flight_causes', 'Org_Airport → Origin', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Org_Airport, count(DISTINCT Origin) n FROM raw_flight_causes GROUP BY ALL)
  UNION ALL
  SELECT 'raw_flight_causes', 'Date → DayOfWeek', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT Date, count(DISTINCT DayOfWeek) n FROM raw_flight_causes GROUP BY ALL)
  UNION ALL
  SELECT 'raw_airports', 'iata_code → ident', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT iata_code, count(DISTINCT ident) n FROM raw_airports GROUP BY ALL)
  UNION ALL
  SELECT 'raw_airports', 'municipality → iso_region', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT municipality, count(DISTINCT iso_region) n FROM raw_airports WHERE municipality IS NOT NULL GROUP BY ALL)
  UNION ALL
  SELECT 'raw_meteostat_cities', 'station_id → (city_name, state)', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT station_id, count(DISTINCT (city_name, state)) n FROM raw_meteostat_cities GROUP BY ALL)
  UNION ALL
  SELECT 'raw_ghcn_daily', 'ID → (Latitude, Longitude, Elevation)', count(*), count(*) FILTER (WHERE n > 1)
  FROM (SELECT ID, count(DISTINCT (Latitude, Longitude, Elevation)) n FROM raw_ghcn_daily GROUP BY ALL)
)
ORDER BY holds DESC, table_name;

-- name: c_fd_derived_minutes
-- title: Derived FDs — ArrDelayMinutes = max(ArrDelay, 0) and ArrDel15 = (ArrDelay >= 15): redundant, not kept
SELECT ArrDelay, ArrDelayMinutes, greatest(ArrDelay, 0) AS max_arrdelay_0, ArrDel15, count(*) AS flights
FROM raw_bts_flights
WHERE ArrDelay IN (-20, -1, 0, 1, 14, 15, 120)
GROUP BY ALL
ORDER BY ArrDelay;

-- name: c_fd_arithmetic
-- title: Arithmetic dependencies between flight time columns (completed BTS flights)
SELECT 'ActualElapsedTime = TaxiOut + AirTime + TaxiIn' AS dependency,
       count(*) AS flights,
       count(*) FILTER (WHERE abs(ActualElapsedTime - (TaxiOut + AirTime + TaxiIn)) > 0.5) AS violations
FROM raw_bts_flights WHERE Cancelled = 0 AND Diverted = 0
UNION ALL
SELECT 'ArrDelay − DepDelay = ActualElapsedTime − CRSElapsedTime',
       count(*),
       count(*) FILTER (WHERE abs(ArrDelay - DepDelay - (ActualElapsedTime - CRSElapsedTime)) > 0.5)
FROM raw_bts_flights WHERE Cancelled = 0 AND Diverted = 0
UNION ALL
SELECT 'ArrDelay = Carrier + Weather + NAS + Security + LateAircraft delay (delayed flights)',
       count(*),
       count(*) FILTER (WHERE abs(ArrDelay - (CarrierDelay + WeatherDelay + NASDelay + SecurityDelay + LateAircraftDelay)) > 0.5)
FROM raw_bts_flights
WHERE Cancelled = 0 AND Diverted = 0 AND ArrDelay >= 15;

-- name: c_fd_arithmetic_violations
-- title: Rows breaking ArrDelay − DepDelay = ActualElapsedTime − CRSElapsedTime
SELECT bts_flight_id, FlightDate, Origin, Dest, CRSDepTime, DepTime, CRSArrTime, ArrTime,
       DepDelay, ArrDelay, CRSElapsedTime, ActualElapsedTime,
       (ArrDelay - DepDelay) - (ActualElapsedTime - CRSElapsedTime) AS discrepancy_min
FROM raw_bts_flights
WHERE Cancelled = 0 AND Diverted = 0
  AND abs(ArrDelay - DepDelay - (ActualElapsedTime - CRSElapsedTime)) > 0.5
ORDER BY abs(discrepancy_min) DESC
LIMIT 8;

-- name: c_fd_route_distance
-- title: (Origin, Dest) → Distance holds for airports but fails for city names — a BTS "city" can contain several airports
SELECT 'Kaggle: city pair' AS granularity, OriginCityName AS origin, DestCityName AS dest,
       list(DISTINCT Distance ORDER BY Distance) AS distinct_distances_mi
FROM raw_kaggle_flights
WHERE OriginCityName = 'Washington, DC' AND DestCityName = 'Chicago, IL'
GROUP BY ALL
UNION ALL
SELECT 'BTS: airport pair', Origin, Dest, list(DISTINCT Distance ORDER BY Distance)
FROM raw_bts_flights
WHERE OriginCityName = 'Washington, DC' AND DestCityName = 'Chicago, IL'
GROUP BY ALL
ORDER BY granularity, origin, dest;

-- name: c_fd_flight_near_key
-- title: Near-key exceptions — the same flight number flown twice on one route and day (cancellation + re-flight, aircraft swap)
SELECT FlightDate, Marketing_Airline_Network AS airline, Flight_Number_Marketing_Airline AS flight_number,
       Operating_Airline AS operated_by, Origin, Dest, CRSDepTime, DepTime, ArrDelay, Cancelled, Tail_Number
FROM raw_bts_flights
QUALIFY count(*) OVER (PARTITION BY FlightDate, Marketing_Airline_Network, Flight_Number_Marketing_Airline, Origin, Dest) > 1
ORDER BY FlightDate, flight_number, CRSDepTime
LIMIT 12;

-- name: c_fd_violation_municipality
-- title: Violation — municipality → state fails in OurAirports (homonym place names)
SELECT municipality, count(DISTINCT iso_region) AS n_regions,
       string_agg(DISTINCT iso_region, ', ' ORDER BY iso_region) AS regions
FROM raw_airports
WHERE municipality IN ('Springfield', 'Columbia', 'Jackson', 'Charleston', 'Augusta', 'Richmond', 'Columbus', 'Washington')
  AND iso_country = 'US'
GROUP BY municipality
ORDER BY n_regions DESC;

-- name: c_fd_violation_org_airport
-- title: Violation — Org_Airport → Origin fails only because of the placeholder '#N/A' (a disguised NULL)
SELECT Org_Airport, count(DISTINCT Origin) AS distinct_origin_codes,
       string_agg(DISTINCT Origin, ', ' ORDER BY Origin) AS origin_codes, count(*) AS rows_
FROM raw_flight_causes
WHERE Org_Airport IN (SELECT Org_Airport FROM raw_flight_causes GROUP BY 1 HAVING count(DISTINCT Origin) > 1)
GROUP BY ALL;

-- name: c_fd_org_airport_without_placeholder
-- title: Treating '#N/A' as NULL, Org_Airport → Origin holds
SELECT count(*) AS lhs_values, count(*) FILTER (WHERE n > 1) AS violating_lhs_values
FROM (SELECT Org_Airport, count(DISTINCT Origin) n FROM raw_flight_causes
      WHERE Org_Airport <> '#N/A' GROUP BY ALL);

-- name: c_fd_violation_date_dow
-- title: Violation — Date → DayOfWeek fails on 2019-03-01: 2019 has no Feb 29, so 2008-02-29 (a Friday) records were folded into March 1 (a Saturday in 2008)
SELECT Date, DayOfWeek, isodow(Date) AS dow_in_2019, count(*) AS rows_
FROM raw_flight_causes
WHERE Date IN (SELECT Date FROM raw_flight_causes GROUP BY 1 HAVING count(DISTINCT DayOfWeek) > 1)
GROUP BY ALL
ORDER BY DayOfWeek;

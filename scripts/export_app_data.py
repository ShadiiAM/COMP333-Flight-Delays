"""Export the small data files the Streamlit app ships with (app/data/*.parquet).

The app never touches the 10 GB raw data or the DuckDB file, so it can run on
Streamlit Community Cloud. Run after scripts/build_db.py:

    uv run python scripts/export_app_data.py
"""

from __future__ import annotations

import duckdb

from flightdelay.features import DB_PATH, ROOT

APP_DATA = ROOT / "app" / "data"

# Delay rate by weather / time bucket, per departure airport and for all airports ('ALL').
AGGREGATES = """
WITH b AS (
  SELECT origin_airport, is_delayed::INT AS delayed,
         CASE WHEN origin_prcp_mm = 0 THEN 'Dry'
              WHEN origin_prcp_mm < 2.5 THEN 'Light (under 2.5 mm)'
              WHEN origin_prcp_mm < 10 THEN 'Moderate (2.5 to 10 mm)'
              ELSE 'Heavy (10 mm or more)' END AS precipitation,
         CASE WHEN origin_prcp_mm = 0 THEN 1 WHEN origin_prcp_mm < 2.5 THEN 2
              WHEN origin_prcp_mm < 10 THEN 3 ELSE 4 END AS precipitation_order,
         CASE WHEN origin_snow_depth_mm > 0 THEN 'Snow on the ground' ELSE 'No snow' END AS snow,
         CASE WHEN origin_snow_depth_mm > 0 THEN 2 ELSE 1 END AS snow_order,
         CASE WHEN origin_wind_speed_kmh < 10 THEN 'Calm (under 10 km/h)'
              WHEN origin_wind_speed_kmh < 20 THEN 'Breezy (10 to 20 km/h)'
              WHEN origin_wind_speed_kmh < 30 THEN 'Windy (20 to 30 km/h)'
              ELSE 'Very windy (30 km/h or more)' END AS wind,
         CASE WHEN origin_wind_speed_kmh < 10 THEN 1 WHEN origin_wind_speed_kmh < 20 THEN 2
              WHEN origin_wind_speed_kmh < 30 THEN 3 ELSE 4 END AS wind_order,
         CASE WHEN origin_tmin_c < -10 THEN 'Below -10 °C'
              WHEN origin_tmin_c < 0 THEN '-10 to 0 °C'
              WHEN origin_tmin_c < 10 THEN '0 to 10 °C'
              WHEN origin_tmin_c < 20 THEN '10 to 20 °C'
              ELSE '20 °C or more' END AS temperature,
         CASE WHEN origin_tmin_c < -10 THEN 1 WHEN origin_tmin_c < 0 THEN 2 WHEN origin_tmin_c < 10 THEN 3
              WHEN origin_tmin_c < 20 THEN 4 ELSE 5 END AS temperature_order,
         month::VARCHAR AS month, month AS month_order,
         lpad(crs_dep_hour::VARCHAR, 2, '0') || ':00' AS hour, crs_dep_hour AS hour_order,
         year::VARCHAR AS year, year AS year_order
  FROM flight_features
),
long AS (
  SELECT 'precipitation' AS dimension, precipitation AS bucket, precipitation_order AS bucket_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'snow', snow, snow_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'wind', wind, wind_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'temperature', temperature, temperature_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'month', month, month_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'hour', hour, hour_order, origin_airport, delayed FROM b
  UNION ALL SELECT 'year', year, year_order, origin_airport, delayed FROM b
)
SELECT dimension, bucket, bucket_order, coalesce(origin_airport, 'ALL') AS iata_code,
       count(*) AS flights, sum(delayed) AS delayed
FROM long
GROUP BY GROUPING SETS ((dimension, bucket, bucket_order, origin_airport), (dimension, bucket, bucket_order))
ORDER BY dimension, iata_code, bucket_order
"""

EXPORTS = {
    "weather_daily": """SELECT iata_code, date, tmax_c, tmin_c, tavg_c, prcp_mm, snow_depth_mm, wind_speed_kmh,
                               pressure_hpa, snow_depth_method
                        FROM weather_daily ORDER BY iata_code, date""",
    "airports": """SELECT iata_code, airport_name, city_key, in_scope, latitude, longitude
                   FROM dim_airport ORDER BY iata_code""",
    "airlines": "SELECT airline_code, airline_name FROM dim_airline ORDER BY airline_code",
    "routes": """SELECT origin_airport, dest_airport, airline_code, count(*) AS flights,
                        avg(is_delayed::INT) AS delay_rate, median(distance_mi) AS distance_mi,
                        median(crs_elapsed_min) AS crs_elapsed_min, min(year) AS first_year, max(year) AS last_year
                 FROM flight_features GROUP BY ALL ORDER BY origin_airport, flights DESC""",
    "aggregates": AGGREGATES,
}


def main() -> None:
    APP_DATA.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        for name, query in EXPORTS.items():
            target = APP_DATA / f"{name}.parquet"
            con.execute(f"COPY ({query}) TO '{target}' (FORMAT parquet, COMPRESSION zstd)")
            rows = con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchall()[0][0]
            print(f"{target.relative_to(ROOT)}: {rows:,} rows, {target.stat().st_size / 1e3:,.0f} kB")


if __name__ == "__main__":
    main()

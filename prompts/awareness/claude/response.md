# Dataset descriptions and row values, from memory only

None of the specific row values in Parts B and C are recalled. Each value there is an **estimate** based on typical behaviour or climate norms, and none should be used as data. For Part A, I'm confident about some details and have marked the less certain ones.

---

## Part A: Dataset descriptions

### 1. BTS "Marketing Carrier On-Time Performance (Beginning January 2018)"

- **Publisher:** US DOT Bureau of Transportation Statistics (Office of Airline Information), on TranStats. *Confident.*
- **One row:** one scheduled domestic nonstop flight leg by a reporting carrier. It records both the **marketing** carrier (the brand on the ticket) and the **operating** carrier (who flies it, e.g., a regional). *Confident.*
- **Size:** roughly 7–8 million rows per pre-COVID year (about 600–700k per month). There are about 110–120 columns. *Approximate.*
- **Time range:** January 2018 onward, updated monthly with a lag of about 2 months.
- **Key columns:**
  - Date fields: `Year`, `Month`, `DayofMonth`, `DayOfWeek`, `FlightDate`
  - Marketing carrier: `Marketing_Airline_Network`, `Operated_or_Branded_Code_Share_Partners`, `Flight_Number_Marketing_Airline`
  - Operating carrier: `Operating_Airline`, `Flight_Number_Operating_Airline`, `Tail_Number`
  - Route: `Origin`, `Dest`, `Distance`
  - Departure: `CRSDepTime`, `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`
  - Arrival: `CRSArrTime`, `ArrTime`, `ArrDelay`, `ArrDel15`
  - Taxi and flight time: `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `AirTime`
  - Disruptions: `Cancelled`, `CancellationCode`, `Diverted`
  - Delay causes: `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`
  - Many `Div*` diversion columns
- **Quirks:**
  - Times are local hhmm integers. Midnight can appear as `2400`, and flights crossing midnight need care.
  - Delay-cause columns are filled only when the arrival delay is 15 minutes or more.
  - The `Div*` columns are almost entirely empty.
  - Downloads come as one zipped CSV per month, with a trailing empty column.
  - Only carriers above the revenue-share reporting threshold are included.
  - Regional codeshare flights (e.g., AA 5xxx, UA 3xxx) have a marketing flight number that differs from the operating one. The tail number belongs to the operating carrier.

### 2. Kaggle `arvindnagaonkar/flight-delay`

- **Publisher:** Kaggle user Arvind Nagaonkar. The data is derived from the BTS Marketing Carrier table above.
- **One row:** one flight leg (BTS schema).
- **Size and range:** *Moderately confident, partly a guess.* It covers about 2018 to 2023/2024, roughly 25–30M rows, with about 110–120 columns similar to BTS. It was distributed as a large CSV and/or Parquet.
- **Quirks:** It inherits all the BTS quirks. *Guess:* it may have been updated over time, so its end date depends on the version, and the column set may be trimmed or retyped compared with the raw BTS files.

### 3. Kaggle `guillemservera/global-daily-climate-data`

- **Publisher:** Kaggle user Guillem Servera. The data is sourced from **Meteostat**. *Fairly confident.*
- **One row:** one station/city on one day.
- **Files:** `daily_weather.parquet`, plus `cities.csv` and `countries.csv` lookup tables.
- **Size:** roughly 1,200+ cities (capitals and major cities). On the order of 20–30 million rows and about 14 columns. *Approximate.*
- **Columns:** `station_id`, `city_name`, `date`, `season`, `avg_temp_c`, `min_temp_c`, `max_temp_c`, `precipitation_mm`, `snow_depth_mm`, `avg_wind_dir_deg`, `avg_wind_speed_kmh`, `peak_wind_gust_kmh`, `avg_sea_level_pres_hpa`, `sunshine_total_min`.
- **Time range:** varies by station. Some go back to the 1800s; the end is about 2023/2024 depending on the version.
- **Quirks:**
  - Many values are missing. Snow depth and sunshine are very sparse.
  - Missing snow is usually NaN rather than 0.
  - Each city is mapped to a single station, which may be an airport outside the city.
  - Station coverage has gaps over the years.

### 4. Kaggle `nachiketkamod/weather-dataset-us`

- **I don't know this dataset well. Everything here is a guess.**
- It is probably daily weather for US cities, likely state capitals, given the `city_name`/`state` columns in Part C. It is probably sourced from Meteostat, possibly as a US subset of the dataset above.
- It probably uses similar columns (`avg_temp_c`, `precipitation_mm`, `snow_depth_mm`, `avg_sea_level_pres_hpa`, …) with a `state` column added.
- I can't give row counts or the time range reliably.

### 5. Kaggle `undersc0re/flight-delay-and-causes`

- **Publisher:** Kaggle user "undersc0re". The data is derived from BTS on-time data.
- **One row:** one flight. *Partly a guess:* possibly only delayed flights are included.
- **Size:** about 480k rows and about 29 columns. *Moderately confident on the order of magnitude.*
- **Columns:** it uses the older "ASA Data Expo"-style names: `DayOfWeek`, `Date`, `DepTime`, `ArrTime`, `CRSArrTime`, `UniqueCarrier`, `Airline`, `FlightNum`, `TailNum`, `ActualElapsedTime`, `CRSElapsedTime`, `AirTime`, `ArrDelay`, `DepDelay`, `Origin`, `Org_Airport`, `Dest`, `Dest_Airport`, `Distance`, `TaxiIn`, `TaxiOut`, `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`.
- **Time range:** *Guess:* the first half of 2019.
- **Quirks:**
  - It appears to be a filtered subset, not the full population, so delay rates are biased upward.
  - The date format and source year aren't clearly documented.

---

## Part B: BTS 2019 rows (all estimated, not recalled)

I can't recall individual flight records. Tail numbers can't be meaningfully estimated, so I've left them unknown rather than invent registrations.

For the times and delays, I used a typical on-time flight as a stand-in: departing a few minutes early, arriving about 5–10 minutes early. Real values for any given row could be very different, including large delays or cancellations.

| FlightDate | airline | flight_number | Origin | Dest | CRSDepTime | Tail_Number | DepTime | DepDelay | ArrDelay | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| 2019-01-15 | WN | 1388 | PHX | HOU | 1500 | unknown | 1457 | -3 | -8 | Estimate |
| 2019-01-23 | DL | 2285 | BOS | MCO | 2002 | unknown | 1958 | -4 | -10 | Estimate |
| 2019-03-03 | DL | 2024 | ATL | DAY | 1628 | unknown | 1625 | -3 | -7 | Estimate |
| 2019-04-14 | AA | 5799 | PHX | ABQ | 2005 | unknown | 2001 | -4 | -6 | Estimate |
| 2019-04-28 | B6 | 1479 | DCA | FLL | 1959 | unknown | 1955 | -4 | -9 | Estimate |
| 2019-09-10 | B6 | 51 | BOS | MCO | 0610 | unknown | 0605 | -5 | -12 | Estimate |
| 2019-10-21 | AA | 4155 | BNA | DCA | 1431 | unknown | 1427 | -4 | -8 | Estimate |
| 2019-11-08 | DL | 2163 | BOS | DTW | 1718 | unknown | 1714 | -4 | -9 | Estimate |
| 2019-12-01 | DL | 1295 | SLC | LAS | 1125 | unknown | 1121 | -4 | -7 | Estimate |
| 2019-12-30 | UA | 3952 | IAD | GSO | 1755 | unknown | 1751 | -4 | -8 | Estimate |

AA 5799, AA 4155 and UA 3952 are regional codeshare flights, so in BTS their `Tail_Number` belongs to the operating regional carrier.

---

## Part C: Meteostat daily rows (all estimated from climate norms, not recalled)

| city_name | state | date | avg_temp_c | precipitation_mm | snow_depth_mm | avg_sea_level_pres_hpa | Source |
|---|---|---|---|---|---|---|---|
| Tallahassee | Florida | 2018-07-16 | ~28 | ~3 (summer storms likely; highly uncertain) | 0 / likely NaN | ~1017 | Estimate |
| Tallahassee | Florida | 2020-01-02 | ~16 | ~0 (uncertain) | 0 / likely NaN | ~1018 | Estimate |
| Boston | Massachusetts | 2020-03-15 | ~5 | ~0 | 0 / likely NaN | ~1022 | Estimate |
| Oklahoma City | Oklahoma | 2020-04-28 | ~19 | ~0 (uncertain; spring storms common) | 0 / likely NaN | ~1012 | Estimate |
| Boise | Idaho | 2021-06-14 | ~20 | 0 | 0 / likely NaN | ~1014 | Estimate |

In Meteostat-derived files, snow depth for these stations on these dates is most likely **missing (NaN)** rather than a recorded 0.

To get the true values, pull the rows from the BTS monthly CSVs and the Meteostat-based files directly.

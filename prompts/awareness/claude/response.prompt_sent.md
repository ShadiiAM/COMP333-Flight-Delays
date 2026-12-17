Answer from your own knowledge only. Do not run code, read files or search the web. If you do not know something, say so; a guess must be labelled as a guess.

**Part A: describe these datasets** (for each: publisher, what one row is, approximate number of rows and columns, the most important column names, the time range, and any known quirks or problems):
1. The US Bureau of Transportation Statistics (BTS) "Marketing Carrier On-Time Performance (Beginning January 2018)" table on TranStats.
2. The Kaggle dataset `arvindnagaonkar/flight-delay`.
3. The Kaggle dataset `guillemservera/global-daily-climate-data`.
4. The Kaggle dataset `nachiketkamod/weather-dataset-us`.
5. The Kaggle dataset `undersc0re/flight-delay-and-causes`.

**Part B: complete these real BTS rows from 2019.** For each flight, give `Tail_Number`, `DepTime` (actual departure, hhmm), `DepDelay` and `ArrDelay` (minutes). For each row, also say whether you are recalling it or estimating.

| FlightDate | airline | flight_number | Origin | Dest | CRSDepTime | Tail_Number | DepTime | DepDelay | ArrDelay |
|---|---|---|---|---|---|---|---|---|---|
| 2019-01-15 | WN | 1388 | PHX | HOU | 1500 | ? | ? | ? | ? |
| 2019-01-23 | DL | 2285 | BOS | MCO | 2002 | ? | ? | ? | ? |
| 2019-03-03 | DL | 2024 | ATL | DAY | 1628 | ? | ? | ? | ? |
| 2019-04-14 | AA | 5799 | PHX | ABQ | 2005 | ? | ? | ? | ? |
| 2019-04-28 | B6 | 1479 | DCA | FLL | 1959 | ? | ? | ? | ? |
| 2019-09-10 | B6 | 51 | BOS | MCO | 0610 | ? | ? | ? | ? |
| 2019-10-21 | AA | 4155 | BNA | DCA | 1431 | ? | ? | ? | ? |
| 2019-11-08 | DL | 2163 | BOS | DTW | 1718 | ? | ? | ? | ? |
| 2019-12-01 | DL | 1295 | SLC | LAS | 1125 | ? | ? | ? | ? |
| 2019-12-30 | UA | 3952 | IAD | GSO | 1755 | ? | ? | ? | ? |

**Part C: complete these real Meteostat daily rows** (city-level station of the named US city). Give the daily average temperature (°C), precipitation (mm), snow depth (mm) and average sea-level pressure (hPa). Say whether you are recalling or estimating.

| city_name | state | date | avg_temp_c | precipitation_mm | snow_depth_mm | avg_sea_level_pres_hpa |
|---|---|---|---|---|---|---|
| Tallahassee | Florida | 2018-07-16 | ? | ? | ? | ? |
| Tallahassee | Florida | 2020-01-02 | ? | ? | ? | ? |
| Boston | Massachusetts | 2020-03-15 | ? | ? | ? | ? |
| Oklahoma City | Oklahoma | 2020-04-28 | ? | ? | ? | ? |
| Boise | Idaho | 2021-06-14 | ? | ? | ? | ? |

Answer in Markdown, with Parts B and C as tables.

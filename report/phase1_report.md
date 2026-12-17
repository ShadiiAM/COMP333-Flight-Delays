# COMP 333 — Phase 1 Report
## Predicting Flight Delays from Weather Conditions

> Every number in this report was produced by the queries in `sql/analysis/` (results in `report/analysis/*.md`) on the database built by `scripts/build_db.py`.

---

## A. Topic and data-science task

**Topic.** Flight delays cost airlines and passengers time and money, and weather is one of their most visible causes. The project studies how daily weather conditions at the departure and arrival airports relate to flight delays, and builds a model that predicts whether a flight will be delayed.

**Prediction task.** Given a scheduled US domestic flight (date, scheduled departure/arrival time, airline, origin and destination airport, distance) and the weather on that day at the origin airport (and at the destination when available), predict whether the flight will **arrive 15 minutes or more late**.

| | |
|---|---|
| Task type | **Classification** (binary) |
| Target | `is_delayed` = 1 if arrival delay ≥ 15 min, else 0 — the official BTS/DOT `ArrDel15` definition |
| Unit of prediction | one scheduled flight that operated (cancelled/diverted flights have no arrival delay) |
| Scope | US domestic flights departing 15 major US cities (18 airports), 2018-01-01 → 2021-12-31 |
| Model table | 6,098,083 flights |
| Class balance | 16.3 % delayed (2018 18.2 %, 2019 18.2 %, 2020 9.4 % — COVID-19, 2021 16.9 %) |

Only information known **before departure** is used as input. Actual times, taxi times and the delay-cause columns (`CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`) are known only after the flight and are excluded from the features (target leakage); they are used for analysis only.

**Why these 15 cities.** The cities were selected by data availability. Wind, pressure and snow depth were only available from Meteostat, for 49 US cities (mostly state capitals), and airport-station temperature and precipitation from NOAA GHCN only up to 2021, so only cities covered by both sources in 2018–2021 could be given complete and consistent weather inputs. Of the 33 such cities with departing flights, the 15 with the most departures were kept, over 90 % of these cities' departures (the others are small airports such as Cheyenne, Helena and Santa Fe). They include major hubs (Atlanta, Denver, Phoenix, Boston, Washington DC) and span snowy, desert, humid-subtropical, Pacific and tropical climates, giving 6.2 million flights to 296 destination airports. The main limitation is that some of the largest hubs (Chicago, Dallas/Fort Worth, New York, Los Angeles) are absent from the weather data, so the results apply to these airports rather than to the whole US.

---

## B. Summary of the collected datasets

### B.1 Data sources

| # | Dataset | Provider / source | Format | Role in the project |
|---|---|---|---|---|
| 1 | **On-Time Performance — Marketing Carrier** (2018–2021) | U.S. Bureau of Transportation Statistics (BTS), TranStats — transtats.bts.gov | 48 monthly CSV files (zip) | Main flight table: every domestic flight of the reporting US airlines, incl. cancellations and diversions, with airport codes and flight numbers |
| 2 | **Flight Delay 2018–2023** (`arvindnagaonkar/flight-delay`) | Kaggle (derived from BTS) | 2 Parquet files | A filtered copy of #1; kept for record linkage — shows exactly which flights the copy removed |
| 3 | **Global Daily Climate** (`guillemservera/global-daily-climate-data`) | Kaggle (from the Meteostat API) | 1 Parquet + 2 CSV | Daily city weather: temperature, precipitation, snow depth, wind, pressure |
| 4 | **Weather Dataset (US)** (`nachiketkamod/weather-dataset-us`) | Kaggle (NOAA GHCN-Daily) | 1 CSV (8.4 GB) | Daily weather measured at airport stations: temperature, precipitation |
| 5 | **OurAirports** | ourairports.com open data | 1 CSV | Airport names, coordinates, IATA codes — places airports to find their weather station |
| 6 | **Flight Delay and Causes** (`undersc0re/flight-delay-and-causes`) | Kaggle | 1 CSV | Airline code → airline name; data-quality case study (relabelled 2008 data) |

### B.2 Statistics

Raw files as downloaded (`report/stats/dataset_stats.csv`):

| Dataset / file | Files | Rows | Columns | Size (MB) |
|---|---:|---:|---:|---:|
| BTS On-Time Performance 2018–2021 (stored as Parquet) | 48 | 27,274,649 | 120 | 749.7 |
| Kaggle `Flight_Delay.parquet` | 1 | 30,132,672 | 30 | 772.2 |
| Kaggle `features_added.parquet` | 1 | 30,132,631 | 41 | 818.8 |
| Meteostat `daily_weather.parquet` | 1 | 27,635,763 | 15 | 244.4 |
| Meteostat `cities.csv` | 1 | 1,245 | 8 | 0.1 |
| Meteostat `countries.csv` | 1 | 214 | 11 | 0.02 |
| GHCN `Weather Data (US).csv` | 1 | 155,840,906 | 9 | 8,367.8 |
| OurAirports `airports.csv` | 1 | 86,322 | 19 | 12.8 |
| *Flight Delay and Causes* `Flight_delay.csv` | 1 | 484,551 | 29 | 93.5 |
| **Total** | **56** | **271,588,953** | | **11,059.3** |

(The BTS monthly downloads are ≈ 34 MB zip / ≈ 300–345 MB CSV each; they were converted to Parquet on download.)

**Integrated database:** 20 tables — 10 raw (incl. 2 reference tables), 9 clean, 1 feature table (`report/analysis/b_datasets.md`). After scoping to 2018–2021 and the 15 cities:

| Scoped data | Rows |
|---|---:|
| BTS flights departing the 18 airports (296 destination airports) | 6,246,813 |
| Kaggle copy of those flights | 5,159,718 |
| Meteostat city-days (49 US cities) | 71,588 |
| GHCN station-days (all `USW` airport stations) | 1,842,870 |
| Resolved daily weather (18 airports × 1,461 days) | 26,298 |
| Model table `flight_features` | 6,098,083 |

### B.3 Entity-relationship diagram

![ERD](../figures/erd.png)

*Generated from the primary/foreign keys of the database with `scripts/draw_erd.py`.*

| Entity | Key | Relationships |
|---|---|---|
| **Flight** (`flights_clean`, 6,246,813) | `flight_id` | many flights → 1 airline; → 1 origin airport; → 1 destination airport; → 1 day of weather at the origin airport |
| **Airport** (`dim_airport`, 296) | `iata_code` | many airports → 1 city; many airports → 0..1 GHCN station (the 18 scoped airports) |
| **City** (`dim_city`, 288) | `city_key` ("Atlanta, GA") | many cities → 0..1 Meteostat station |
| **Weather station** (`dim_weather_station`, 65) | `station_id` | 16 GHCN airport stations + 49 Meteostat city stations |
| **Daily weather** (`weather_daily`, 26,298) | (airport, date) | one resolved weather record per scoped airport per day |
| **Airline** (`dim_airline`, 15) | `airline_code` | 1 airline → many flights |
| **Flight features** (`flight_features`, 6,098,083) | `flight_id` | 1 : 0..1 with Flight — the model input |

---

## C. Data integration

### C.1 Integration process

All sources are loaded into a single **DuckDB** database by `scripts/build_db.py`, which runs three SQL stages (`sql/pipeline/`) in a medallion layout; each layer is also exported as **Delta Lake** tables. The build ends with 16 automated consistency checks.

1. **Raw (bronze)** — each source loaded as-is, only filtered to the scope.
2. **Clean (silver)** — dimension tables with primary/foreign keys, weather from both sources resolved into one record per airport per day, cleaned flights, record-linkage tables.
3. **Features (gold)** — one model-ready row per flight with the day's weather at origin and destination.

Integration steps:

- **Flights ↔ airports:** BTS IATA codes → OurAirports (name, coordinates).
- **Airports ↔ GHCN weather:** spatial join — each scoped airport gets the nearest GHCN airport station (`USW…`) by great-circle (haversine) distance, requiring ≥ 1,300 of the 1,461 days observed.
- **Cities ↔ Meteostat weather:** BTS city key "City, ST" ↔ Meteostat (city name, full state name), through a state reference table.
- **Two weather sources → one record per airport-day:** unit conversion, plausibility checks, conflict detection and a source-priority rule.
- **Airlines:** BTS marketing-carrier codes ↔ names from *Flight Delay and Causes*, with missing airlines added manually.
- **Record linkage** of both secondary flight sources against BTS.

### C.2 Integration cases (examples)

**1. Corrupted record in the official source.** One line of the BTS August 2018 file (an SJC → AUS flight on 2018-08-01) contains stray byte-order-mark bytes (`EF BB`) instead of the airline code, which makes the file invalid UTF-8. The converter falls back to Latin-1 so no record is lost; the record itself is out of scope.

**2. Schema mismatch — state names.** Meteostat stores the full state name ("Georgia"); BTS city keys use the abbreviation ("Atlanta, GA"). A state reference table maps one to the other for all 15 scoped cities.

**3. Inconsistency inside BTS — city name vs. state column.** BTS files DCA and IAD under the city "Washington, **DC**" but gives their state as **VA** (where the airports physically are); likewise CVG is "Cincinnati, **OH**" in state **KY**. The city name is the *market*, the state column the *airport location*. Taking the state from the state column made the Washington weather match fail, so the state is taken from the city name.

**4. Homonyms — matching on city name alone is wrong.** Joining BTS cities to Meteostat on the name alone gives 40 matches, **8 of them wrong** (Springfield, MO → Springfield, IL; Columbia, MO → Columbia, SC; Charleston, SC → Charleston, WV; Jackson, WY → Jackson, MS; Albany, GA → Albany, NY; Augusta, GA → Augusta, ME; Columbus, GA and Columbus, MS → Columbus, OH). Matching on (city, state) gives 32 matches, none wrong.

**5. One city name, several airports.** "Washington, DC" = DCA (440,533 departures) + IAD (317,988); "Phoenix, AZ" = PHX (639,934) + Mesa Gateway AZA (22,352); "Columbus, OH" = CMH (159,438) + Rickenbacker LCK (4,340). Weather is therefore joined per airport, not per city. OurAirports also names cities differently: IAD's municipality is "Dulles", HNL's "Honolulu, Oahu".

**6. Spatial join — choosing the right weather station.** Using the station nearest to the *city centre* picks the wrong station for 6 of the 18 airports (Denver → the old Stapleton station instead of Denver International; Atlanta → Peachtree-DeKalb instead of Hartsfield-Jackson; also AUS, BDL, SMF, IAD). From the *airport* coordinates, every major airport is within 2.4 km of its station; LCK and AZA have no station of their own and share CMH's (20 km) and PHX's (35 km).

**7. Unit mismatch.** GHCN stores tenths of °C and tenths of mm. Boston Logan, 4 Jan 2018 (bomb cyclone): raw `PRCP = 343` → 34.3 mm, `TMAX = -10` → −1.0 °C, identical to Meteostat after conversion.

**8. Conflicting values between the two weather sources.** On 826 airport-days the sources disagree by > 5 °C (max/min temperature) or > 10 mm (precipitation): Denver 458 (Meteostat's "Denver" station is in the city, 30 km from the airport — cold fronts reach them at different times: 10 Oct 2019 airport −1.6 °C vs. city 27.2 °C), Dulles 213 (the Washington city station is downtown, ~39 km away; nights there are 2.8 °C warmer on average), Austin 142 (downtown station 1.9 °C warmer at night — urban heat island), Sacramento 13. **Resolution rule:** temperature and precipitation come from the GHCN *airport* station (26,295 of 26,298 airport-days), with Meteostat as fallback; wind, pressure and snow depth exist only in Meteostat.

**9. Record linkage — Kaggle "Flight Delay" vs. official BTS.** Without flight numbers, Kaggle rows were matched on date, airline, origin/destination city, scheduled times and departure/arrival delay. **All 5,159,718 Kaggle rows match a BTS flight** (4 ambiguous, 0 unmatched). The linkage reveals how the copy was made:

| BTS flights (scope) | in BTS | in Kaggle | % kept |
|---|---:|---:|---:|
| cancelled | 134,235 | 0 | 0 % |
| diverted | 14,311 | 0 | 0 % |
| completed, arrived early (< 0 min) | 4,044,016 | 4,043,919 | 100 % |
| completed, exactly on time (0 min) | 120,377 | 120,302 | 99.94 % |
| completed, **1–14 min late** | **938,367** | **0** | **0 %** |
| completed, delayed (≥ 15 min) | 995,501 | 995,495 | 100 % |

The Kaggle copy silently dropped every flight that arrived 1–14 minutes late — 15 % of completed flights, exactly the cases nearest the decision boundary — which is why the official BTS data is used for the model.

**10. Record linkage — *Flight Delay and Causes* is relabelled 2008 data.** Matching its in-scope rows to BTS on operating carrier + flight number + date + airports finds 1,977 of 111,244 (1.78 %), but only **7** of them with the same arrival delay — the matches are flight numbers that happen to be reused. Its `DayOfWeek` column agrees with the 2019 calendar in January–February but with the **2008** calendar from March on (100 % from April), it contains US Airways (which stopped flying in 2015), and 2019-03-01 contains both Friday and Saturday rows — the 2008 leap day (Friday 29 Feb) folded into 1 March. It is therefore only used as an airline-name lookup.

**11. Historical facts vs. a current reference table.** OurAirports is a *current* snapshot, while the flights are from 2018–2021. Two BTS airports therefore find no match: Palm Beach International (PBI, 27,270 arriving flights) is now listed under the IATA code **DJT** after being renamed, and Williston, ND (ISN) was replaced by the new Williston Basin airport (**XWA**). Both are destination-only airports, so only their name and coordinates stay NULL.

**12. Missing reference data.** The airline names come from *Flight Delay and Causes*, which lacks Spirit (NK), Allegiant (G4) and Virgin America (VX); these were added manually.

### C.3 Functional dependencies

Candidate FDs were verified on the full scoped data with SQL (`GROUP BY X HAVING COUNT(DISTINCT Y) > 1`). FDs were also discovered automatically with **Desbordante** (HyFD, max. LHS size 2) on a 200,000-row sample of the BTS flights — 12 minimal FDs, and all 11 single-attribute ones hold on the full table (e.g. `Origin → OriginCityName`, `Dest → DestCityName`, `FlightDate → DayOfWeek`, `ArrDelay → ArrDel15`, `Distance → DistanceGroup`) — and on *Flight Delay and Causes* (10 FDs, e.g. `TailNum → UniqueCarrier`, `Airline → UniqueCarrier`).

| Table | Functional dependency | Holds? | Note |
|---|---|---|---|
| BTS | FlightDate → Year, Month, DayofMonth, DayOfWeek | ✔ | |
| BTS | Origin → OriginCityName, OriginAirportID | ✔ | flights only need the airport code; city comes via `dim_airport` |
| BTS | Distance → DistanceGroup | ✔ | 250-mile bands |
| BTS | ArrDelay → ArrDelayMinutes, ArrDel15 | ✔ | derived: max(ArrDelay, 0) and ArrDelay ≥ 15 → redundant columns not kept |
| BTS | DepDelay → DepDelayMinutes, DepDel15 | ✔ | same |
| BTS | (Origin, Dest) → Distance | ✘ 4 of 1,415 routes | **time-dependent:** BTS re-measured routes — Denver → Durango 250 mi until Oct 2019, 251 mi after; Phoenix → Des Moines 1,150 → 1,149 mi from Oct 2018. Holds within each period. |
| BTS | (FlightDate, Airline, FlightNumber, Origin, Dest) → row | ✘ 3 of 6,246,810 | near-key; the exceptions are real (same flight number flown twice: aircraft swap, re-scheduled departure) |
| Kaggle | (OriginCity, DestCity) → Distance | ✘ 164 of 1,238 | with city names a "route" mixes airports (Washington, DC → Chicago, IL: 577, 588, 601, 612 mi) |
| Kaggle | (Date, Airline, Origin, Dest, CRSDepTime) → CRSArrTime | ✘ 6,540 | no flight number in the copy → no natural key |
| *Flight Delay and Causes* | UniqueCarrier → Airline; TailNum → UniqueCarrier | ✔ | |
| *Flight Delay and Causes* | Org_Airport → Origin | ✘ 1 value | the violating "name" is the placeholder `#N/A` (disguised null); holds once treated as NULL |
| *Flight Delay and Causes* | Date → DayOfWeek | ✘ 1 date | 2019-03-01 — the folded 2008 leap day |
| OurAirports | iata_code → ident | ✔ | 9,052 IATA codes |
| OurAirports | municipality → region | ✘ 225 of 8,045 | homonyms: Columbus (6 US states), Jackson (5), Columbia, Springfield, Washington (3) |
| Meteostat / GHCN | station_id → (city, state) / (lat, lon, elevation) | ✔ | |

**Arithmetic dependencies** between the flight time columns (6,098,267 completed BTS flights):

| Dependency | Violations |
|---|---:|
| ActualElapsedTime = TaxiOut + AirTime + TaxiIn | 0 |
| ArrDelay = CarrierDelay + WeatherDelay + NASDelay + SecurityDelay + LateAircraftDelay (995,501 delayed flights) | 0 |
| ArrDelay − DepDelay = ActualElapsedTime − CRSElapsedTime | 184 |

The last dependency is used to **repair and impute data**: 6 flights on 2018-01-31 have a scheduled duration exactly 1,440 min (one day) too long (Denver → Seattle: 1,645 min instead of 205), recovered as `ActualElapsedTime − (ArrDelay − DepDelay)`; and missing arrival delays are recovered from it (D.1). The remaining violations are flagged (D.2).

---

## D. Data preparation

### D.1 Null data

**Flights (BTS).** Most missing values are *structural* — they depend on what happened to the flight:

| Pattern | Rows | Handling |
|---|---:|---|
| Cancelled flights: no departure/arrival times (DepTime 97.9 % NULL, ArrTime/ArrDelay 100 %) | 134,235 | kept in `flights_clean` with `flight_status = 'cancelled'`; no target → not in the model table |
| Diverted flights: ArrDelay 100 % NULL | 14,311 | same, `flight_status = 'diverted'` |
| Diversion detail columns (`Div1…`, `DivArrDelay`, …) ≈ 99.8 % NULL; `CancellationCode` 97.85 % NULL | — | not applicable for most flights; diversion blocks 2–5 dropped |
| Delay-cause columns NULL for **every** completed flight that was not delayed and for **none** of the 995,501 delayed ones | 5,102,685 | "not applicable" → 0 |
| Completed flights with NULL `ArrDelay` (all actual times present), Delta, mostly May 2018 | 81 | 75 recovered with `ArrDelay = DepDelay + ActualElapsed − CRSElapsed` — every recovered value is exactly 0, i.e. zero delays were lost on export; 6 also lack `DepDelay` → target unknown, excluded |
| Scheduled duration missing or ≤ 0 | 5 | replaced by the route median |

**Weather and other sources.**

| Source / column | % null | Handling |
|---|---:|---|
| Meteostat `peak_wind_gust_kmh` | 100 | column dropped |
| Meteostat `sunshine_total_min` | 99.94 | column dropped |
| GHCN `EVAP` | 100 | column dropped |
| Meteostat `snow_depth_mm` | 14.89 (Honolulu 100, Boston 99, Sacramento 17, Phoenix 7) | rule-based imputation (below) |
| Meteostat `avg_wind_dir_deg` | 12.73 | kept as NULL, not used as a feature |
| Meteostat `avg_sea_level_pres_hpa` | 5.16 | interpolation / monthly mean |
| Meteostat `avg_wind_speed_kmh` | 0.93 (Denver 14) | interpolation / monthly mean |
| GHCN `PRCP` | 0.05 (SMF 10 days, BNA 2), plus 3 station-days missing entirely (SMF) | fallback to Meteostat |
| *Flight Delay and Causes* `Org_Airport` / `Dest_Airport` | 0 real NULLs, but 1,177 / 1,479 rows contain the text `#N/A` | converted to NULL (disguised nulls) |
| OurAirports name/coordinates for PBI, ISN | 2 of 296 airports | left NULL (codes changed since 2021, see C.2 case 11) |
| Destination weather in the model table | 81.4 % (4,960,996 of 6,098,083) | structural: destination outside the 18 airports; kept NULL in the database, imputed at model time with Feature-engine (`MeanMedianImputer`, fitted on training years only); `dest_in_scope` acts as the missing-indicator |

**Imputation rules for the daily weather** (each imputed value is labelled with its method in `weather_daily`):

| Variable | Rule | Airport-days |
|---|---|---|
| Temperature | GHCN airport station → fallback Meteostat | 26,295 GHCN / 3 Meteostat |
| Precipitation | GHCN → Meteostat → airport-month median | 26,283 / 14 / 1 |
| Snow depth | observed; NULL on a day with min. temp > 0 °C → 0 (`warm_day_zero`); remaining NULL → 0, flagged (`unknown_zero`) | 22,927 / 3,025 / 346 |
| Wind speed | NULL → mean of nearest observed values before and after if both within 3 days (`interpolated`), else the airport's mean for that month | 26,094 / 3 / 201 |
| Pressure | same | 24,896 / 1,054 / 348 |

**Examples.** Boston, 2018-01-02: snow depth NULL with min. temperature −15.5 °C → 0, flagged `unknown_zero`; Boston, 2018-01-12: NULL with min. temperature +3.9 °C → 0 (`warm_day_zero`). Denver pressure on 2019-03-10 is missing between 1,004.7 hPa (9 Mar) and 1,018.9 hPa (11 Mar) → 1,011.8 hPa (`interpolated`). Nashville precipitation on 2020-12-30 is missing in *both* sources → December median for Nashville (0 mm). Delta IAD → JFK on 2018-05-01: ArrDelay NULL, DepDelay −7, scheduled 76 min, actual 83 min → ArrDelay = −7 + 83 − 76 = 0.

### D.2 Outlier detection

**Univariate detection on flight columns** (completed flights):

| Variable | Min | Q1 | Q3 | Max | IQR fences | % IQR outliers | % \|z\| > 3 |
|---|---:|---:|---:|---:|---|---:|---:|
| DepDelay (min) | −131 | −5 | 4 | 2,962 | [−18.5, 17.5] | 14.61 | 1.57 |
| ArrDelay (min) | −233 | −15 | 5 | 2,965 | [−45, 35] | 8.85 | 1.53 |
| TaxiIn (min) | 0 | 4 | 8 | 1,426 | [−2, 14] | 6.46 | 1.71 |
| Distance (mi) | 54 | 391 | 977 | 5,095 | [−488, 1,856] | 6.30 | 1.90 |
| CRSElapsedTime (min) | 1 | 90 | 165 | 1,410 | [−22.5, 277.5] | 5.59 | 1.91 |
| TaxiOut (min) | 0 | 11 | 19 | 1,439 | [−1, 31] | 4.71 | 1.68 |

Delays are heavily right-skewed: the IQR rule flags 8.9 % of arrivals (every flight > 35 min late) and 14.6 % of departures, so it is not a sensible removal rule (figure: `figures/arr_delay_outliers.png`). Extreme delays are real events: they are **kept and flagged** (> 24 h late: 108 flights, > 2 h early: 3; largest: Nashville → Raleigh/Durham on 21 Nov 2019, 2,965 min late).

**Impossible and inconsistent values.** 6 flights have a scheduled duration exactly one day too long → repaired with the arithmetic FD; 5 have a scheduled duration missing or ≤ 0 (e.g. −30 min) → route median; 184 completed flights cannot be trusted and are excluded from the model table — 176 violate the time arithmetic in a way that cannot be repaired (e.g. Salt Lake City → Sacramento on 2018-01-31 scheduled for 1,410 min, producing a fake −147 min "delay"), 6 have no recoverable arrival delay, 2 have an impossible schedule.

**Contextual outliers.** Scheduled durations far from their route's norm (route-level z-score > 6) expose suspicious schedules: Atlanta → Minneapolis scheduled for 910 min on 2021-04-01 (route mean 159 min, z = 95) and the corrupted Salt Lake City → Sacramento row above (1,410 min vs. a route mean of 108 min, z = 76).

**Anomalous codes.** 55,767 cancellations carry code D ("security"), but 54,322 of them fall in March–May 2020: in April 2020, 27,936 of 74,349 scheduled departures (38 %) were cancelled with code D. These are COVID-19 schedule cuts recorded under "security", so the cause code cannot be taken at face value.

**Weather outliers** — z-score computed *within each airport*, because climates differ: precipitation 2.25 % of airport-days with |z| > 3, snow depth 1.95 %, wind 0.89 %, pressure 0.41 %, temperature < 0.1 %. The most extreme days are real events and are kept: Honolulu 201 mm of rain on 6 Dec 2021 (Kona storm, z = 26), 250 mm of snow on the ground at DCA and IAD on 14 Jan 2019, Boston 61 km/h mean wind on 2 Mar 2018 (nor'easter). A multivariate **Isolation Forest** (scikit-learn, contamination 0.5 %) on the six weather variables flags 132 of 26,298 airport-days whose *combination* of values is unusual — led by the Denver blizzard of 26 Nov 2019, Atlanta's snow and ice storm of 17 Jan 2018 and the Texas freeze of 15 Feb 2021 in Austin.

**Sanity check of the integrated data.** Delay rate by origin weather: dry 13.8 %, light precipitation (< 10 mm) 20.1 %, heavy precipitation 27.1 %, snow on the ground 24.0 % — the weather signal the model will learn from.

### D.3 Data transformation

| Source | Result | Transformation |
|---|---|---|
| `CRSDepTime` / `CRSArrTime` (zero-padded HHMM text, e.g. `'0905'`) | hour, minute | cast + split; non-standard `'2400'` (midnight, 12 flights) → hour 0 |
| Departure hour, month | `dep_hour_sin/cos`, `month_sin/cos` | cyclic encoding (23 h is next to 0 h) |
| `FlightDate`, `DayOfWeek` | calendar features, `is_weekend` | |
| `Cancelled`, `Diverted` (0/1) | `flight_status` | combined into one categorical |
| `ArrDelay` | `is_delayed` | binary target (≥ 15 min), completed flights only |
| `ArrDelayMinutes`, `ArrDel15`, `DepDelayMinutes`, `DepDel15` | not kept | redundant (derived FDs) |
| Delay-cause columns (NULL when not delayed) | `*_delay_min` | NULL → 0 for completed flights |
| `Origin` / `Dest` (IATA) | `origin_airport` / `dest_airport` → `dim_airport` | foreign keys; city via `dim_airport` |
| GHCN `TMAX` / `TMIN` / `PRCP` (tenths) | °C, mm | unit conversion ÷ 10 |
| Two weather sources | `weather_daily` → `origin_*` / `dest_*` features | conflict resolution + join on (airport, date) |
| `tmax_c`, `tmin_c` | `origin_temp_range_c` | derived feature |
| Post-flight columns | excluded | target leakage |
| Airline / airports (categorical) | encoded at model time | LightGBM native categoricals / one-hot for logistic regression |

All preparation steps were implemented twice — in SQL (`sql/pipeline/02_clean.sql`) and in pandas (`notebooks/d_preparation_pandas.ipynb`) — and the notebook verifies that both produce identical results on all 6,246,813 flights and 26,298 airport-days. (One subtlety found: SQL `ROUND` rounds halves away from zero, NumPy rounds halves to even.)

---

## E. Tools and systems

| Purpose | Tool |
|---|---|
| Storage, SQL integration engine | **DuckDB** (single database file, also queried from Python) |
| SQL IDE, exploration, ERD review | **DataGrip** |
| Python development, notebooks | **PyCharm**, Jupyter |
| Data preparation | **pandas**, NumPy |
| Imputation / feature engineering | **Feature-engine**, scikit-learn |
| Functional-dependency discovery | **Desbordante** (HyFD) |
| Outlier detection | SQL / pandas (IQR, z-score), scikit-learn **Isolation Forest** |
| Data lake layers | **Delta Lake** (`deltalake`) — bronze / silver / gold tables |
| Visualization | **Matplotlib**, Graphviz (ERD) |
| Modelling (planned) | scikit-learn (logistic regression), **LightGBM** / XGBoost |
| Deployment (planned) | **Streamlit** web application |
| Environment, version control | uv (Python 3.12), Git + GitHub |

---

## Appendix — reproducing the results

```bash
bash scripts/download_data.sh          # all sources (Kaggle token in ~/.kaggle/access_token; BTS from transtats.bts.gov)
uv run python scripts/build_db.py      # DuckDB database + Delta tables + stats + 16 checks
uv run python scripts/run_analysis.py  # report/analysis/*.md
uv run python scripts/draw_erd.py      # figures/erd.png
```

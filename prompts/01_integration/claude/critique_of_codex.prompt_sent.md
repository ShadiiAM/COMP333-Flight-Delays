Another AI assistant was given the question below and produced the answer that follows it. Act as a critical reviewer.

1. Which of its recommendations are correct and important?
2. Which are wrong, risky or unsupported by the data shown in the question? Explain why, citing the data where possible.
3. What important points did it miss?
4. If you had to merge its answer with your own best judgment, what would the final recommendation be (short list)?

Answer from your own knowledge and the material below only. Answer in Markdown.

=== QUESTION GIVEN TO THE OTHER ASSISTANT ===

I am a university student building a data science pipeline for a course project. I need your help with the **data integration** stage.

**Task.** Binary classification: predict whether a US domestic flight arrives 15+ minutes late (BTS `ArrDel15`), using only information known before departure: schedule, airline, route, and the day's weather at the origin airport and, when available, the destination airport. Scope: 2018-01-01 to 2021-12-31, flights departing 15 US cities (18 airports). Weather wanted per flight: daily temperature (max/min/avg), precipitation, snow depth, wind speed and sea-level pressure.

**Sources already collected** (schemas and real sample rows are in the data context below):
1. BTS On-Time Performance (Marketing Carrier): one row per scheduled flight.
2. Meteostat daily weather (Kaggle "Global Daily Climate"): city-level stations, with a cities file giving each station's city, state and coordinates.
3. NOAA GHCN-Daily (Kaggle "Weather Dataset (US)"): station-level daily TMAX/TMIN/PRCP with station coordinates.
4. OurAirports `airports.csv`: airport names and coordinates.
5. Kaggle "Flight Delay and Causes": wanted only for airline code → airline name.
6. Kaggle "Flight Delay" (arvindnagaonkar): another flight table covering the same period.

**Please answer:**
1. Design the integration: which tables to build (entities, primary keys, foreign keys), and the exact join keys between every pair of sources.
2. How should each flight be matched to the weather at its origin airport and at its destination airport? Be precise about the station-matching rule and the date key.
3. Where can the two weather sources disagree or overlap, and how should conflicts be resolved?
4. What entity-resolution problems do you expect when joining these sources (names, codes, units, types, formats)? Point to concrete evidence in the sample rows where you can.
5. Should source 6 be used, and how? What would you check before trusting it?
6. Which checks would you run after integration to prove the joins are correct (row counts, key uniqueness, match rates, ...)?
7. Which functional dependencies would you expect to hold in the flight data, and how would you use them?

Answer in Markdown, with SQL or pandas snippets where they help. Say clearly when you are unsure.

---

# Data context for the integration stage

All facts below were produced by `scripts/prompt_context.py` from the raw tables (each source loaded as-is, only filtered to 2018-2021 and to flights departing 15 US cities).

## 1. BTS On-Time Performance, Marketing Carrier (flights; 120 columns in the file, a subset shown)

Rows (after scope filter): 6,246,813

Columns (22): `FlightDate` DATE, `Marketing_Airline_Network` VARCHAR, `Operating_Airline` VARCHAR, `Flight_Number_Marketing_Airline` BIGINT, `Tail_Number` VARCHAR, `Origin` VARCHAR, `OriginAirportID` BIGINT, `OriginCityName` VARCHAR, `OriginState` VARCHAR, `OriginStateName` VARCHAR, `Dest` VARCHAR, `DestCityName` VARCHAR, `DestState` VARCHAR, `CRSDepTime` VARCHAR, `CRSArrTime` VARCHAR, `CRSElapsedTime` DOUBLE, `Distance` DOUBLE, `Cancelled` DOUBLE, `Diverted` DOUBLE, `DepDelay` DOUBLE, `ArrDelay` DOUBLE, `ArrDel15` DOUBLE

Sample rows:

| FlightDate | Marketing_Airline_Network | Operating_Airline | Flight_Number_Marketing_Airline | Tail_Number | Origin | OriginAirportID | OriginCityName | OriginState | OriginStateName | Dest | DestCityName | DestState | CRSDepTime | CRSArrTime | CRSElapsedTime | Distance | Cancelled | Diverted | DepDelay | ArrDelay | ArrDel15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2021-12-22 00:00:00 | WN | WN | 1785 | N405WN | ATL | 10397 | Atlanta, GA | GA | Georgia | GSP | Greer, SC | SC | 2210 | 2305 | 55.0 | 153.0 | 0.0 | 0.0 | 7.0 | -8.0 | 0.0 |
| 2019-01-15 00:00:00 | DL | OO | 3633 | N260SY | SLC | 14869 | Salt Lake City, UT | UT | Utah | SFO | San Francisco, CA | CA | 0820 | 0952 | 152.0 | 599.0 | 0.0 | 0.0 | 52.0 | 50.0 | 1.0 |
| 2020-01-17 00:00:00 | DL | OO | 4213 | N702BR | SLC | 14869 | Salt Lake City, UT | UT | Utah | PIH | Pocatello, ID | ID | 1715 | 1816 | 61.0 | 150.0 | 0.0 | 0.0 | -2.0 | -6.0 | 0.0 |
| 2018-06-29 00:00:00 | AA | OH | 5355 | N229PS | BNA | 10693 | Nashville, TN | TN | Tennessee | DCA | Washington, DC | VA | 1312 | 1559 | 107.0 | 562.0 | 0.0 | 0.0 | 12.0 | 9.0 | 0.0 |

## 2. Meteostat via Kaggle 'Global Daily Climate' - cities file (US rows)

Rows (after scope filter): 49

Columns (8): `station_id` VARCHAR, `city_name` VARCHAR, `country` VARCHAR, `state` VARCHAR, `iso2` VARCHAR, `iso3` VARCHAR, `latitude` DOUBLE, `longitude` DOUBLE

Sample rows:

| station_id | city_name | country | state | iso2 | iso3 | latitude | longitude |
|---|---|---|---|---|---|---|---|
| 72438 | Indianapolis | United States of America | Indiana | US | USA | 39.7499884227 | -86.1700480568 |
| 72488 | Carson City | United States of America | Nevada | US | USA | 39.1638484894 | -119.766395306 |
| 72439 | Springfield | United States of America | Illinois | US | USA | 39.8200099885 | -89.650016522 |
| 72353 | Oklahoma City | United States of America | Oklahoma | US | USA | 35.4700429474 | -97.5186835142 |

## 3. Meteostat daily weather (US stations, 2018-2021)

Rows (after scope filter): 71,588

Columns (14): `station_id` VARCHAR, `city_name` VARCHAR, `date` TIMESTAMP, `season` VARCHAR, `avg_temp_c` DOUBLE, `min_temp_c` DOUBLE, `max_temp_c` DOUBLE, `precipitation_mm` DOUBLE, `snow_depth_mm` DOUBLE, `avg_wind_dir_deg` DOUBLE, `avg_wind_speed_kmh` DOUBLE, `peak_wind_gust_kmh` DOUBLE, `avg_sea_level_pres_hpa` DOUBLE, `sunshine_total_min` DOUBLE

Sample rows:

| station_id | city_name | date | season | avg_temp_c | min_temp_c | max_temp_c | precipitation_mm | snow_depth_mm | avg_wind_dir_deg | avg_wind_speed_kmh | peak_wind_gust_kmh | avg_sea_level_pres_hpa | sunshine_total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 74389 | Augusta | 2020-02-14 00:00:00 | Winter |  | -18.3 | -0.6 | 0.0 | 254.0 |  |  |  |  |  |
| 72509 | Boston | 2021-05-26 00:00:00 | Spring | 23.6 | 17.2 | 33.3 | 7.1 |  | 219.0 | 23.4 |  | 1013.3 |  |
| 72214 | Tallahassee | 2019-03-31 00:00:00 | Spring | 18.3 | 11.1 | 25.6 | 0.3 | 0.0 | 278.0 | 11.2 |  | 1016.6 |  |
| 74389 | Augusta | 2020-05-15 00:00:00 | Spring |  | 8.3 | 17.2 | 15.7 | 0.0 |  |  |  |  |  |

## 4. NOAA GHCN-Daily via Kaggle 'Weather Dataset (US)' (stations whose ID starts with USW)

Rows (after scope filter): 1,842,870

Columns (9): `ID` VARCHAR, `DATE` DATE, `TMAX` INTEGER, `TMIN` INTEGER, `EVAP` INTEGER, `PRCP` INTEGER, `Latitude` DOUBLE, `Longitude` DOUBLE, `Elevation` DOUBLE

Sample rows:

| ID | DATE | TMAX | TMIN | EVAP | PRCP | Latitude | Longitude | Elevation |
|---|---|---|---|---|---|---|---|---|
| USW00093718 | 2020-08-20 00:00:00 | 289 | 228 |  | 0 | 33.8161 | -78.7206 | 8.8 |
| USW00004236 | 2018-09-07 00:00:00 | 289 | 58 |  | 0 | 44.4186 | -123.3258 | 95.1 |
| USW00054757 | 2020-03-31 00:00:00 | 61 | 11 |  | 5 | 42.1078 | -77.9842 | 637.6 |
| USW00012849 | 2018-05-02 00:00:00 | 283 | 239 |  | 0 | 26.0789 | -80.1622 | 0.9 |

Units as stored in the file (not documented in the Kaggle dataset).

## 5. OurAirports airports.csv (rows with an IATA code)

Rows (after scope filter): 9,052

Columns (10): `ident` VARCHAR, `type` VARCHAR, `name` VARCHAR, `latitude_deg` DOUBLE, `longitude_deg` DOUBLE, `elevation_ft` BIGINT, `iso_country` VARCHAR, `iso_region` VARCHAR, `municipality` VARCHAR, `iata_code` VARCHAR

Sample rows:

| ident | type | name | latitude_deg | longitude_deg | elevation_ft | iso_country | iso_region | municipality | iata_code |
|---|---|---|---|---|---|---|---|---|---|
| MZ-0005 | small_airport | Paradise Island Airport | -21.614999771118 | 35.338001251221 | 30 | MZ | MZ-I | Santa Carolina | NTC |
| NTAR | medium_airport | Rurutu Airport | -22.434099197387695 | -151.36099243164062 | 18 | PF | PF-U-A |  | RUR |
| LIRZ | large_airport | Perugia San Francesco d'Assisi – Umbria International Airport | 43.095901 | 12.5132 | 697 | IT | IT-55 | Perugia (PG) | PEG |

## 6. Kaggle 'Flight Delay and Causes' (airline names wanted from it)

Rows (after scope filter): 484,551

Columns (9): `Date` DATE, `UniqueCarrier` VARCHAR, `Airline` VARCHAR, `FlightNum` BIGINT, `Origin` VARCHAR, `Org_Airport` VARCHAR, `Dest` VARCHAR, `Dest_Airport` VARCHAR, `ArrDelay` BIGINT

Sample rows:

| Date | UniqueCarrier | Airline | FlightNum | Origin | Org_Airport | Dest | Dest_Airport | ArrDelay |
|---|---|---|---|---|---|---|---|---|
| 2019-05-13 00:00:00 | WN | Southwest Airlines Co. | 27 | DAL | Dallas Love Field | HOU | William P. Hobby Airport | 53 |
| 2019-01-08 00:00:00 | WN | Southwest Airlines Co. | 3669 | SFO | San Francisco International Airport | SAN | San Diego International Airport (Lindbergh Field) | 62 |
| 2019-01-23 00:00:00 | WN | Southwest Airlines Co. | 2359 | SMF | Sacramento International Airport | ONT | Ontario International Airport | 23 |

## 7. Kaggle 'Flight Delay' (arvindnagaonkar) - also flight records

Rows (after scope filter): 5,159,718

Columns (8): `FlightDate` VARCHAR, `Marketing_Airline_Network` VARCHAR, `OriginCityName` VARCHAR, `DestCityName` VARCHAR, `CRSDepTime` BIGINT, `CRSArrTime` BIGINT, `DepDelay` DOUBLE, `ArrDelay` DOUBLE

Sample rows:

| FlightDate | Marketing_Airline_Network | OriginCityName | DestCityName | CRSDepTime | CRSArrTime | DepDelay | ArrDelay |
|---|---|---|---|---|---|---|---|
| 2019-04-07 | DL | Boston, MA | Philadelphia, PA | 1025 | 1209 | -7.0 | -21.0 |
| 2020-09-20 | DL | Salt Lake City, UT | Tucson, AZ | 1514 | 1604 | -2.0 | -9.0 |
| 2018-08-05 | DL | Atlanta, GA | Detroit, MI | 1752 | 1952 | 1.0 | -15.0 |

=== THE OTHER ASSISTANT'S ANSWER ===

The integration should use **BTS as the authoritative flight table**, with separate airport, airline, station, and daily-weather tables. Weather joins must preserve one row per BTS flight.

There is one important limitation: **observed weather for an entire day is generally unavailable before departure**. Same-day maximum temperature, precipitation totals, and average wind include future observations. To meet your prediction requirement, use weather forecasts issued before departure, or earlier daily observations whose publication time precedes departure. Same-day observed weather can support a retrospective experiment, but that experiment would contain temporal leakage.

I use your original source numbering below: **source 5** supplies airline names; **source 6** is the additional flight dataset. These appear under data-context headings 6 and 7.

## 1. Tables and exact join keys

Keep raw source tables unchanged, with a source-file identifier and source-row identifier. Build the following normalized tables.

| Table | Primary key | Important fields and foreign keys |
|---|---|---|
| `airport` | `airport_id` — internal surrogate | Name, coordinates, country, timezone |
| `airport_code_map` | `(code_system, code, valid_from)` | `airport_id` FK, `valid_to`; supports BTS numeric IDs and IATA codes |
| `airline` | `airline_id` | Canonical airline name |
| `airline_code_map` | `(code_system, code, valid_from)` | `airline_id` FK, `valid_to`, name provenance |
| `flight` | `flight_id` — surrogate | BTS fields; origin/destination airport FKs; marketing/operating airline FKs; label |
| `weather_station` | `(source, station_id)` | Coordinates, elevation, coordinate provenance |
| `station_weather_daily` | `(source, station_id, observation_date)` | Standardized weather, quality flags, original values |
| `airport_station_map` | `(airport_id, source, mapping_version, rank)` | Station FK, distance, matching method, validity dates |
| `flight_weather` | `(flight_id, airport_role)` | `airport_role ∈ {origin,destination}`; selected date and per-variable values/provenance |

If different variables come from different stations, use an additional provenance table keyed by `(flight_id, airport_role, variable)`.

Do **not** declare a natural flight key unique without testing it. A candidate is:

```text
FlightDate
+ Marketing_Airline_Network
+ Flight_Number_Marketing_Airline
+ Origin
+ Dest
+ CRSDepTime
```

Investigate collisions before deduplicating; they might represent duplicate ingestion, schedule changes, or genuinely distinct records. `Tail_Number` is not a reliable flight key.

### Join graph

| Relationship | Exact join or matching rule |
|---|---|
| BTS origin → airport | Resolve `OriginAirportID` through the BTS-code crosswalk; initially populate/validate it using normalized `Origin = OurAirports.iata_code` |
| BTS destination → airport | Normalized `Dest = OurAirports.iata_code`; use `DestAirportID` as an additional identity check if available among the full 120 BTS columns |
| BTS marketing airline → airline | Normalized `Marketing_Airline_Network` → appropriate airline-code mapping |
| BTS operating airline → airline | Normalized `Operating_Airline` → appropriate airline-code mapping, separately from marketing airline |
| Airline-name source → airline mapping | Normalized `UniqueCarrier` → carrier code, **after confirming its code system and carrier role** |
| Meteostat daily → Meteostat metadata | Exact string equality: `daily.station_id = cities.station_id` |
| NOAA daily → NOAA station dimension | Exact string equality: `daily.ID = station.station_id` |
| Airport → weather station | Spatial matching described below; store the resulting mapping |
| Flight → weather | Selected station plus explicit weather-date key, separately for origin and destination |
| Meteostat ↔ NOAA | No direct ID join. Use a verified station crosswalk if available; otherwise compare through their airport/date assignments |
| Additional flight dataset → BTS | No guaranteed exact join is possible from the displayed columns; use only restricted validation matching |

Normalize codes with trimming and uppercase, but preserve the original strings. Never join airport or station tables directly on city names.

Before joining OurAirports, resolve duplicate or ambiguous IATA matches. Its 9,052 rows are global: the sample includes Mozambique, French Polynesia, and Italy. Validate domestic airport candidates using country and relevant territories, coordinates, airport type, and BTS geography. Do not treat every IATA-coded row as a US airport.

## 2. Matching flights to origin and destination weather

### Station assignment

Match stations to **all distinct airports appearing as either origin or destination**. The 18 origin airports do not cover all destinations: your samples include GSP and PIH.

A reproducible initial rule is:

1. Obtain verified physical station coordinates where possible.
2. For each airport and weather source, calculate geodesic distance to eligible stations.
3. Retain stations within **50 km**.
4. Rank by distance, breaking ties by station ID.
5. Freeze the mapping version before evaluating the model.
6. For each date and variable, use the highest-ranked station with an acceptable observation; otherwise return null.

Fifty kilometres is a proposed project policy, not a universal meteorological standard. Inspect the distances and terrain, and compare sensitivity to a stricter threshold. Do not silently assign a distant station when none qualifies.

If station eligibility uses completeness, estimate completeness from the training period or independent metadata—not future test-period availability.

**A specific uncertainty:** the Meteostat cities file provides city coordinates, which may be city-centre coordinates rather than physical station coordinates. Without verified station metadata, call this a **city-weather proxy assignment** and record the matching distance as distance to that proxy. It does not establish that a station is physically near the airport.

NOAA coordinates repeat in daily records. Verify that each station has consistent coordinates before extracting its station dimension; investigate relocations or metadata errors.

### Date keys

Distinguish the flight’s local departure date, the destination’s local scheduled arrival date, the weather’s observation date, and the time the weather became available.

For a retrospective same-day-weather analysis:

- **Origin:** use BTS `FlightDate`, interpreted as the origin’s local scheduled departure date.
- **Destination:** use the destination’s **local scheduled arrival date**.

Do not automatically use `FlightDate` for destination weather. Flights can arrive after midnight.

Derive scheduled arrival using verified airport timezones:

```text
scheduled_departure_local = FlightDate + parsed CRSDepTime
scheduled_departure_utc   = localize departure using origin timezone
scheduled_arrival_utc     = scheduled_departure_utc + CRSElapsedTime
scheduled_arrival_local   = convert arrival to destination timezone
destination_weather_date = date(scheduled_arrival_local)
```

Validate the resulting local arrival time against `CRSArrTime`. Investigate DST ambiguity and inconsistent schedules rather than forcing a match. Handle BTS `2400` according to the documented time convention, including its date rollover.

For the **strict predeparture model**:

- Define a prediction cutoff, such as scheduled departure.
- Use only records with `available_at <= prediction_cutoff`.
- With forecasts, select the latest permissible issuance for the origin/departure and destination/arrival valid dates.
- With observed daily data, select the latest fully completed daily observation available by the cutoff.

The supplied daily tables contain no publication timestamps. Therefore, they cannot alone prove point-in-time availability. Even “yesterday’s weather” requires a documented availability assumption.

Once station selection produces a unique airport/date table, the retrospective join is:

```sql
SELECT f.*,
       o.max_temp_c AS origin_max_temp_c,
       d.max_temp_c AS destination_max_temp_c
FROM flight AS f
LEFT JOIN airport_weather_daily AS o
  ON o.airport_id = f.origin_airport_id
 AND o.weather_date = f.origin_weather_date
LEFT JOIN airport_weather_daily AS d
  ON d.airport_id = f.dest_airport_id
 AND d.weather_date = f.dest_weather_date;
```

Require `airport_weather_daily` to be unique on `(airport_id, weather_date, mapping_version)` and include the mapping version in the production join.

## 3. Weather overlap and conflict resolution

The displayed sources overlap on:

- Maximum temperature
- Minimum temperature
- Precipitation

Only Meteostat supplies the requested average temperature, snow depth, wind speed, and sea-level pressure in these extracts. NOAA `EVAP` is evaporation; it cannot substitute for precipitation or snow depth.

Disagreements can result from:

- Different physical stations, elevations, and local climates.
- Different daily observation windows.
- Unit conversions and rounding.
- Missing-value, trace-precipitation, and quality-control conventions.
- Meteostat processing or gap filling.
- Shared underlying observations: the two sources may not be independent.

Use a documented, deterministic policy. A reasonable starting policy is:

1. Prefer verified nearby NOAA observations for TMAX, TMIN, and PRCP once units and quality handling are confirmed.
2. Use Meteostat as fallback for those variables.
3. Use Meteostat for its additional variables.
4. Preserve each value’s source, station, distance, date, and fallback status.
5. Record disagreements rather than averaging them away.

This preference is provisional: a verified airport Meteostat station can be more suitable than a distant NOAA station. Assess proximity and quality before finalizing source priority, without using flight-delay outcomes.

Do not label `(TMAX + TMIN) / 2` as observed daily average temperature. If used, store it as a separately named estimate.

## 4. Concrete entity-resolution problems

| Issue | Evidence and treatment |
|---|---|
| Marketing versus operating carrier | The SLC→SFO sample has marketing `DL` and operating `OO`. Preserve both roles and resolve names separately. |
| City names versus airport identity | DCA has `DestCityName = Washington, DC` but `DestState = VA`. These describe different geographic concepts. Use airport codes and coordinates. |
| Multiple airports per city | Fifteen cities contain eighteen origin airports. City-level joins can merge distinct airports. |
| Airport-code namespaces | `ATL`, numeric BTS ID `10397`, and OurAirports `ident` belong to different namespaces. Crosswalk them explicitly. |
| Station-code namespaces | Meteostat `72509` and NOAA `USW...` IDs are unrelated identifiers unless a verified crosswalk establishes otherwise. Preserve station IDs as strings. |
| Dates and timestamps | BTS dates display midnight timestamps; source 6 has strings such as `2019-04-07`. Parse explicitly. A midnight value is not evidence of a UTC observation time. |
| HHMM representations | BTS has `"0820"`; source 6 stores integer times. Normalize integer `820` to `"0820"` before comparison. Validate minutes and `2400`. |
| State representations | Meteostat uses `Indiana`; BTS uses both `GA` and `Georgia`. Use a state crosswalk for validation, not name-only linkage. |
| Unicode and airport naming | The airline-name source contains `San Diego International Airport (Lindbergh Field)`, including a nonbreaking space. Normalize text for comparisons while retaining originals. |
| Missing weather | Augusta has missing average temperature, wind, and pressure. Missing snow depth also appears in Boston. Null does not mean zero. |
| Floating-point labels | `ArrDel15`, `Cancelled`, and `Diverted` are doubles. Validate allowed values, then convert to nullable Boolean/integer types. |
| Historical identity | Current airport and carrier metadata may not describe 2018–2021 accurately. Retain effective dates where possible. |

### NOAA units require verification

Standard GHCN-Daily conventions suggest:

```text
TMAX / 10 → °C
TMIN / 10 → °C
PRCP / 10 → mm
```

For example, `TMAX = 289`, `TMIN = 228` plausibly mean 28.9°C and 22.8°C; `PRCP = 5` plausibly means 0.5 mm.

However, **the Kaggle file’s units are undocumented**, so these are hypotheses until checked against its lineage or authoritative station/date records. Also verify sentinel values, trace handling, and whether quality flags were discarded.

Keep raw values alongside standardized values. Convert elevation feet to metres if using OurAirports elevation; the NOAA elevation unit also needs confirmation.

## 5. Whether to use source 6

Use the additional flight table for **validation and coverage analysis initially**. Do not append it to BTS or treat overlapping rows as independent observations.

It has 5,159,718 scoped rows versus BTS’s 6,246,813, but that difference alone does not identify missing flights: duplication, filters, and coverage could differ.

Its displayed columns omit airport codes and flight numbers. The best available comparison key is:

```text
parsed FlightDate
+ Marketing_Airline_Network
+ normalized OriginCityName
+ normalized DestCityName
+ normalized CRSDepTime
+ normalized CRSArrTime
```

This is a **candidate comparison key**, not a reliable flight identifier. Multiple airports and flights can share it. Compare only groups that are unique on both sides, and report ambiguous groups separately.

Before trusting it, check:

- Original provenance, BTS product/version, and extraction date.
- Monthly, carrier, and city coverage, including cancellations and diversions.
- Exact duplicates and candidate-key collisions.
- Agreement on delays for uniquely matched records.
- Whether delayed-only or complete-case filtering occurred.
- Whether airport codes, flight numbers, or authoritative record identifiers can be recovered.

Never use delays to construct the identity match and then cite delay agreement as independent validation. Enrichment would require stronger identifiers and demonstrated compatibility.

## 6. Post-integration checks

### Cardinality and keys

- Preserve **6,246,813 rows** in the enriched BTS table before intentional training exclusions.
- Require unique `flight_id`.
- Require unique source/station/date weather keys after resolving raw duplicates.
- Require one resolved airport per flight endpoint.
- Require exactly two `flight_weather` rows per flight if missing weather is represented explicitly.
- Check row counts after every join; any multiplication must be explained.

```python
n_before = len(flights)

enriched = flights.merge(
    origin_weather,
    how="left",
    on=["origin_airport_id", "origin_weather_date"],
    validate="many_to_one",
)

assert len(enriched) == n_before
assert enriched["flight_id"].is_unique
```

Apply the equivalent check to destination weather.

### Match quality and geography

Report separately for origin and destination:

- Airport-code resolution rate.
- Eligible station-assignment rate.
- Weather-date match rate.
- Per-variable nonmissing rate.
- Fallback-source rate and station-distance distribution.

Break these down by airport, month/year, and source. A weather-row match can still contain no usable wind or pressure.

Map airport–station assignments and inspect outliers. Check country/state consistency and station coordinates against known airport locations.

### Dates, values, and provenance

- Audit overnight, DST, and year-boundary flights manually.
- Check whether destination arrival dates require weather beyond 2021-12-31.
- Confirm that source daily-date definitions match the intended observation day.
- Validate `TMIN <= TMAX`; flag unusual values without automatically deleting legitimate extremes.
- Check nonnegative precipitation, snow depth, and wind speed.
- Compare overlapping weather values by airport/date and inspect large residuals.
- For a strict predeparture model, verify every feature’s availability time or document the unverified assumption.

### Labels and model eligibility

Where both fields are present and applicable, check:

```text
ArrDel15 = 1 if ArrDelay >= 15, otherwise 0
```

Investigate disagreements and missing labels. Cancelled and diverted flights often need separate eligibility handling; do not assign missing arrival labels to the on-time class.

Keep an explicit count of every exclusion. Excluding cancellations/diversions changes the population the classifier describes.

Exclude `DepDelay`, `ArrDelay`, actual times, and realized cancellation/diversion status from predictors. They are not known from the specified predeparture information.

## 7. Functional dependencies

These are **expected dependencies to test**, with historical qualifications:

| Expected dependency | Qualification/use |
|---|---|
| `flight_id → all flight attributes` | Guaranteed by the surrogate PK; does not prove absence of duplicate real-world flights |
| Candidate natural flight key `→ flight record` | Hypothesis; test collisions before enforcing |
| `OriginAirportID → Origin, airport identity` | Usually expected within a relevant period; spelling or code changes need investigation |
| `(airport code, effective date) → airport_id` | Requires resolving code reuse and historical changes |
| `(airline code system, code, effective date) → airline_id` | Supports time-aware airline naming |
| `(source, station_id, date) → daily weather values` | Core weather uniqueness constraint |
| `(source, station_id, metadata-valid period) → coordinates, elevation` | Allows station relocation or metadata revisions |
| `(airport_id, source, mapping_version, rank) → station_id` | Makes spatial assignment reproducible |
| Valid `ArrDelay → ArrDel15` | Threshold-derived dependency, subject to label availability |

Some dependencies should **not** be assumed:

- City name does not determine airport.
- Airline plus flight number does not determine route across all dates.
- Marketing airline does not determine operating airline.
- Tail number does not determine flight.
- Route does not determine scheduled elapsed time.
- `OriginState → OriginCityName` does not hold.

Use FD violations to find duplicate imports, conflicting metadata, code ambiguity, and parsing errors. Normalize repeated airport and airline attributes into dimensions, but investigate violations before replacing source values: some reflect legitimate historical changes rather than bad data.

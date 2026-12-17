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

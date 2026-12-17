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

# Data integration design: flight delays with origin and destination weather

The rows you sampled already show several entity-resolution traps. The most important ones:

- **The Meteostat coordinates are city-centroid coordinates, not station locations.**
- **GHCN values are almost certainly integers in tenths of a unit.**
- **City names are ambiguous.** "Augusta" in Meteostat is Augusta, Maine, not Augusta, GA (AGS).
- **Source 6 is almost certainly a derivative of source 1.**

Details follow. Where I'm relying on outside knowledge rather than the data context, I say so.

---

## 1. Integration design: tables, keys and join keys

### 1.1 Target schema

```
dim_airport            PK airport_code (IATA, e.g. 'ATL')
                       UNIQUE bts_airport_id (OriginAirportID, e.g. 10397)
                       icao_ident, name, bts_city_name, state_code, state_name,
                       lat, lon, elevation_m, tz_name

dim_airline            PK carrier_code (e.g. 'WN', 'OO')
                       airline_name, name_source

dim_station            PK station_key  ('GHCN:USW00013874' | 'MS:72509')
                       source, native_id, lat, lon, elevation_m,
                       city_name, state_name, coord_kind ('station'|'city_centroid')

weather_daily          PK (station_key, obs_date)
                       tmax_c, tmin_c, tavg_c, prcp_mm, snwd_mm,
                       wspd_kmh, pres_hpa   -- NULL where the source lacks the field

airport_station_map    PK (airport_code, source, rank)
                       FK airport_code -> dim_airport, FK station_key -> dim_station
                       distance_km, match_method, reviewed (bool)

airport_weather_daily  PK (airport_code, obs_date)   -- consolidated, one row per airport-day
                       each variable + <var>_src provenance column

fact_flight            PK flight_id (surrogate)
                       UNIQUE natural key (see §7)
                       FK origin -> dim_airport, FK dest -> dim_airport
                       FK mkt_carrier -> dim_airline, FK op_carrier -> dim_airline
                       flight_date (local dep date), arr_date_local (derived), ...

model_table            fact_flight
                       LEFT JOIN airport_weather_daily o ON (origin, flight_date)
                       LEFT JOIN airport_weather_daily d ON (dest, arr_date_local)
```

Keep `airport_station_map` as an explicit, inspectable table rather than doing the nearest-station logic inline. You can review it by hand for the 18 origin airports, and it becomes the single place where the weather join is defined.

### 1.2 Pairwise join keys

| Pair | Join key | Notes |
|---|---|---|
| BTS ↔ OurAirports | `Origin` / `Dest` = `iata_code` | Filter `iso_country IN ('US','PR','VI','GU','AS','MP')`. OurAirports gives US territories their own country codes, and BTS includes them. Filter out `type = 'closed'`. Verify `iata_code` is unique after filtering. |
| BTS ↔ BTS (airport id) | `OriginAirportID` → `Origin` | `OriginAirportID` is BTS's stable airport ID, and the IATA code is an attribute of it. Your subset has no `DestAirportID`; add it from the 120-column file if you can. |
| BTS ↔ airline names (src 5) | `Marketing_Airline_Network` = `UniqueCarrier`, and separately `Operating_Airline` = `UniqueCarrier` | Two FK joins to the same `dim_airline`. |
| BTS ↔ GHCN | Indirect: `airport_code` → `airport_station_map` → `ID`, plus a date key | Built from coordinates (OurAirports lat/lon vs GHCN `Latitude`/`Longitude`). |
| BTS ↔ Meteostat | Indirect: `airport_code` → `airport_station_map` → `station_id`, plus a date key | Built by city/state matching (see §2), because the coordinates are city centroids. |
| Meteostat daily ↔ Meteostat cities | `station_id` (both VARCHAR) | `city_name` appears in both tables. Check it agrees and use the cities table as master. |
| Meteostat ↔ GHCN | Same airport, via both map entries, and `date` = `DATE` | Used only for overlap/conflict analysis (§3). |
| OurAirports ↔ src 5 | `iata_code` = `Origin` | Cross-check only: compare `Org_Airport` names with `name`. |
| BTS ↔ src 6 | No real key. Composite: (date, carrier, origin city, dest city, CRSDep, CRSArr) | See §5. Not unique, so don't join it as a feature source. |

---

## 2. Matching each flight to weather

### 2.1 Station-matching rule

**Matching to GHCN (station-level coordinates).**

1. For every airport in `dim_airport` that appears as an origin or destination, compute the haversine distance to every GHCN `USW` station. You have about 1,260 stations (1.84M rows ÷ 1,461 days), so brute force is fine.
2. Keep only stations with acceptable coverage in 2018–2021. For example, require at least 90% of days with non-null TMAX, TMIN and PRCP.
3. Pick the nearest qualifying station within **10 km**. `USW` stations are mostly first-order ASOS stations located at the airport itself, so a true match is usually under 3 km.
4. If nothing qualifies within 10 km, fall back to the nearest one within 25 km and flag `match_method='fallback'`. If nothing is within 25 km, leave the airport unmatched (NULL weather). Don't borrow weather from 100 km away.
5. Review the 18 origin airports by hand. From outside knowledge I believe ATL is `USW00013874` and BOS is `USW00014739`; verify these against the coordinates.

```python
import numpy as np, pandas as pd

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

# stations: one row per ID with coverage
cov = (ghcn.groupby('ID')
           .agg(lat=('Latitude','first'), lon=('Longitude','first'),
                n_days=('DATE','nunique'),
                tmax_ok=('TMAX', lambda s: s.notna().mean()),
                prcp_ok=('PRCP', lambda s: s.notna().mean()))
           .reset_index())
good = cov[(cov.n_days >= 0.9*1461) & (cov.tmax_ok >= 0.9) & (cov.prcp_ok >= 0.9)]

d = haversine_km(airports.lat.values[:,None], airports.lon.values[:,None],
                 good.lat.values[None,:],   good.lon.values[None,:])
best = d.argmin(axis=1)
airports['ghcn_id']   = good.ID.values[best]
airports['ghcn_dist'] = d[np.arange(len(airports)), best]
airports.loc[airports.ghcn_dist > 25, 'ghcn_id'] = None
```

**Matching to Meteostat (city-level).**

The cities file's coordinates are city centroids, not station locations. Indianapolis is listed at 39.7499884227, −86.1700480568, which is downtown; the airport is about 12 km southwest. That high-precision, round-ish pattern looks like Natural Earth populated-places coordinates.

The `station_id`s, from outside knowledge (please verify), are WMO airport stations:

- 72509 = Boston Logan
- 72438 = Indianapolis Intl
- 72353 = Oklahoma City Will Rogers
- 72488, labelled **"Carson City"**, is I believe **Reno-Tahoe airport**, about 40 km away.

So the city label and coordinates describe the city a station was assigned to, not where it is.

The matching rule:

1. Normalize the BTS city to `(city, state_name)`. Split `"Salt Lake City, UT"` on the last comma, then map the state code to its full name.
2. Exact-match against Meteostat `(city_name, state)`. **Never match on city name alone** (§4).
3. Sanity-check the city-centroid-to-airport distance, accepting up to about 40 km. Record it as `distance_km` with `coord_kind='city_centroid'`.
4. In a multi-airport city, all its airports share the one Meteostat station. That's acceptable for wind and pressure, which are regional signals.

Expect Meteostat to cover few destinations. With 49 US stations (many look like state capitals: Carson City, Springfield, Oklahoma City, Augusta, Tallahassee), most destination airports will only get GHCN temperature and precipitation. That's the "when available" case, so represent it with NULLs plus an availability flag.

### 2.2 Date key

**Origin.** Join `FlightDate` = `obs_date`. `FlightDate` is the scheduled **local** departure date. GHCN first-order station days are local-standard-time calendar days, so the two line up.

**Destination.** Join on the **local arrival date**, not `FlightDate`. Red-eyes and late flights arrive the next day.

- Simple rule, correct for virtually all domestic flights: `arr_date = FlightDate + 1 day if CRSArrTime < CRSDepTime else FlightDate`.
- Precise rule: convert departure to UTC using the origin time zone, add `CRSElapsedTime`, then convert to the destination time zone. OurAirports has no time zone, so derive one from lat/lon (e.g. `timezonefinder`). You can also validate the simple rule against this.

**Parsing.** `CRSDepTime`/`CRSArrTime` are zero-padded strings (`'0820'`). BTS uses `'2400'` for midnight; I'm fairly but not fully sure that value appears in the CRS columns, so check.

```python
f['dep_hhmm'] = f.CRSDepTime.astype(int)
f['arr_hhmm'] = f.CRSArrTime.astype(int)
f['arr_date_local'] = f.FlightDate.dt.normalize() + pd.to_timedelta(
    (f.arr_hhmm < f.dep_hhmm).astype(int), unit='D')
```

**Normalize all date types to a plain `DATE` before joining.** You currently have BTS `DATE` (rendered with 00:00:00), Meteostat `TIMESTAMP`, GHCN `DATE`, and source 6 `VARCHAR`. A `TIMESTAMP` vs `DATE` join, or a timezone-aware timestamp, can silently produce zero matches.

**Leakage caveat.** The task says "known before departure", but a daily aggregate for the departure day includes weather after departure (e.g. an evening storm for a morning flight). Decide explicitly whether to:

- treat same-day weather as a forecast proxy (common, but say so in your report), or
- use the previous day's weather (strictly causal), or
- offer both as features.

I'd raise this in the write-up rather than ignore it.

---

## 3. Where the two weather sources overlap or disagree

### 3.1 Variable coverage

| Variable | Meteostat | GHCN (this extract) |
|---|---|---|
| Tmax, Tmin | °C | TMAX, TMIN (tenths °C, see §4) |
| Tavg | °C (often NULL: both Augusta rows) | — |
| Precipitation | mm | PRCP (tenths mm) |
| Snow depth | mm | — (SNWD not in extract) |
| Wind speed | km/h | — |
| Sea-level pressure | hPa | — |

The overlap is limited to **Tmax, Tmin and precipitation**. Wind, pressure, snow depth and Tavg come only from Meteostat, so they exist only for airports in Meteostat cities.

### 3.2 Why the overlapping values can disagree

- **Different station.** The Meteostat station for a city may not be the GHCN station nearest the airport. "Carson City" is really Reno; multi-airport cities share one station.
- **Same station, different processing.** Meteostat partly builds its daily data from GHCN-D and partly from aggregated hourly reports. If it aggregates hourly data in UTC, its day boundary would be shifted relative to GHCN's local day, and Tmax/Tmin could disagree on a given date. **I'm unsure which aggregation Meteostat uses for these stations; test it as below.**
- **Units and rounding.** Tenths vs decimals, and precipitation trace values.
- **Missing values.** One source is NULL where the other has a value.

### 3.3 Resolution policy

1. **Measure before deciding.** For airports with both sources, compare daily values at lag −1, 0 and +1 day. Lag 0 should be clearly best; if lag ±1 matches better, the sources disagree on the day boundary.

    ```sql
    SELECT lag, avg(abs(m.max_temp_c - g.tmax_c)) AS mae_tmax,
           avg(CASE WHEN abs(m.max_temp_c - g.tmax_c) <= 0.6 THEN 1 ELSE 0 END) AS pct_close
    FROM (SELECT unnest([-1,0,1]) AS lag) l
    JOIN ms_daily m ON true
    JOIN airport_station_map mm ON mm.station_key = 'MS:'||m.station_id
    JOIN airport_station_map gm ON gm.airport_code = mm.airport_code AND gm.source='GHCN'
    JOIN ghcn_daily g ON g.station_key = gm.station_key
                     AND g.obs_date = CAST(m.date AS DATE) + l.lag
    GROUP BY lag ORDER BY lag;
    ```

2. **Pick one primary source per variable, and coalesce.** I recommend:
    - **Tmax, Tmin, precipitation:** GHCN primary, because its station is verified by coordinates to be at the airport and its data is NOAA-QC'd. Fall back to Meteostat only when the Meteostat station is the same airport or within about 25 km.
    - **Tavg, snow depth, wind, pressure:** Meteostat only.

3. **Keep provenance.** Store a `<var>_src` column (`'GHCN'`, `'MS'`, or NULL) so the model and your report can see where each value came from.

4. **Flag large disagreements; don't average them.** For example, flag where |ΔTmax| > 3 °C or one source reports precipitation > 5 mm while the other reports 0. Averaging two different stations produces a value that exists nowhere.

5. **Don't silently impute Tavg as (Tmax+Tmin)/2.** If you do, put it in a separate derived column with a flag.

6. **Enforce physical consistency after the merge.** Require Tmin ≤ Tavg ≤ Tmax (checked per row, since sources may be mixed), precipitation ≥ 0, and snow depth ≥ 0.

---

## 4. Expected entity-resolution problems, with evidence

| Problem | Evidence in the samples | Fix |
|---|---|---|
| **GHCN units are tenths, stored as INTEGER** | `USW00012849` (26.08, −80.16, Fort Lauderdale) on 2018-05-02: TMAX 283, TMIN 239. That's 28.3/23.9 °C, and impossible in any unit without dividing by 10. `USW00054757` (western NY, 637 m) on 2020-03-31: 61/11, i.e. 6.1/1.1 °C. This matches the GHCN-D convention (tenths °C, tenths mm). | `tmax_c = TMAX/10.0`, `prcp_mm = PRCP/10.0`. Confirm with the Meteostat comparison in §3: the MAE should be under about 1 °C. |
| **Same city name in different states** | Meteostat "Augusta", station 74389, on 2020-02-14: min −18.3 °C, snow depth **254 mm**. That's Augusta, **Maine**, not Augusta, GA (AGS). "Springfield" is Illinois; BTS also has Springfield MO (SGF) and Springfield, MA area flights. | Always match on (city, state). |
| **City vs. state of the airport** | BTS: `Dest='DCA'`, `DestCityName='Washington, DC'`, `DestState='VA'`. The city string says DC, but the airport is in Arlington, VA. | Don't derive the state from `*CityName`; use the `*State` column, and preferably airport codes. |
| **State format mismatch** | BTS `OriginState='GA'` (code) vs Meteostat `state='Indiana'` (full name). BTS has `OriginStateName`, but your subset has no `DestStateName`. | Use a 2-letter-to-name lookup (BTS `OriginState`/`OriginStateName` pairs give it for free). |
| **City string format** | BTS `'Salt Lake City, UT'` vs Meteostat `'Salt Lake City'`. BTS also uses compounds like `'Dallas/Fort Worth, TX'`. | Split on the last comma. Keep a small manual alias table for compound or renamed cities. |
| **Coordinates mean different things** | Meteostat cities: centroid (Indianapolis downtown). GHCN and OurAirports: actual site. | `coord_kind` column. Use only GHCN/OurAirports for distance matching. |
| **Station label ≠ station location** | Meteostat 72488 labelled "Carson City" (I believe this is Reno airport). | Don't trust Meteostat city labels for distance; trust them only for (city, state) assignment. |
| **Units across tables** | OurAirports `elevation_ft` vs GHCN `Elevation` (m); BTS `Distance` in miles; Meteostat km/h, hPa, mm. | Convert to SI in the dimension tables and name the columns with units. |
| **Types** | `station_id` VARCHAR; `CRSDepTime` VARCHAR `'0820'` in BTS vs BIGINT `1025` in source 6; `Cancelled`/`Diverted`/`ArrDel15` stored as DOUBLE 0.0/1.0; dates as DATE, TIMESTAMP or VARCHAR. | Cast to bool/int, a single DATE type, and zero-padded HHMM, or better, minutes after midnight. |
| **Marketing vs operating carrier** | `DL` marketed / `OO` (SkyWest) operated; `AA` / `OH` (PSA). | Keep both as separate FKs. Delay behaviour is mostly driven by the *operating* carrier. |
| **IATA codes in OurAirports** | 9,052 rows with IATA across the world (Mozambique, French Polynesia, ...). | Filter to US plus territories and non-closed airports, then assert uniqueness of `iata_code`. |
| **Airline names** | Src 5: `'Southwest Airlines Co.'` (legal-style name). Codes can be reused over time (BTS distinguishes them via `DOT_ID`). | Check the code → name FD (§7). Consider the official BTS `L_CARRIER_HISTORY` / `L_UNIQUE_CARRIERS` lookup instead. |
| **Derived columns** | Meteostat `season`. | Drop it and recompute from the date if you need it (and check it's not in the wrong hemisphere, though it's fine for the US). |

**About source 5 (airline names).** Every `ArrDelay` in the sample is positive (53, 62, 23). That suggests the dataset contains **only delayed flights**. It's fine as a code → name lookup, but don't use its rows for anything else. Also check that it covers every code appearing in **both** `Marketing_Airline_Network` and `Operating_Airline`; small regionals such as `ZW`, `G7`, `PT` and `C5` may be missing. The BTS carrier lookup table is the cleaner source; I'd use it, with source 5 as a cross-check.

---

## 5. Source 6 (arvindnagaonkar "Flight Delay")

**Recommendation: don't join it as a feature source. At most, use it as a consistency check against source 1.**

Reasons:

- **It's almost certainly derived from the same BTS Marketing Carrier file.** It has identical column names (`Marketing_Airline_Network`, `OriginCityName`, `CRSDepTime`, ...) and covers the same period. It adds no independent information, and none of its 8 columns are missing from source 1.
- **It has no usable key.** It has no flight number, tail number, or airport codes, only city names. In multi-airport cities, two flights by the same carrier at the same scheduled time from different airports are indistinguishable. Any join would fan out or need fuzzy disambiguation.
- **Unioning it would duplicate flights.** Most of its 5.16M rows are presumably also among your 6.25M, which would bias the model and leak between train and test splits.
- **Your scope filter differs.** It must have been applied via `OriginCityName`, not airport codes, so "15 cities" may not mean the same 18 airports.

**What I'd check before trusting it** (useful as an independent check on your BTS load):

1. **Subset test.** What fraction of its rows match a BTS row on (date, carrier, origin city, dest city, CRSDep, CRSArr)? Expect close to 100% if it's a derivative.
2. **Why 5.16M vs 6.25M?** Are the ~1.09M missing rows the cancelled and diverted flights (whose `ArrDelay` is NULL), particular months, or particular carriers? Compare monthly counts and the cancelled share of the missing rows.
3. **Value agreement on matched rows.** `DepDelay` and `ArrDelay` should be identical. Any difference means one of the files was modified.
4. **Key ambiguity rate.** How many of its rows match more than one BTS row?
5. **Provenance.** Read the Kaggle description: which BTS table was it built from, and was it cleaned or sampled?

```sql
WITH s6 AS (
  SELECT CAST(FlightDate AS DATE) d, Marketing_Airline_Network c,
         OriginCityName oc, DestCityName dc, CRSDepTime dep, CRSArrTime arr,
         DepDelay, ArrDelay
  FROM src6),
b AS (
  SELECT CAST(FlightDate AS DATE) d, Marketing_Airline_Network c,
         OriginCityName oc, DestCityName dc,
         CAST(CRSDepTime AS INT) dep, CAST(CRSArrTime AS INT) arr,
         DepDelay, ArrDelay
  FROM bts)
SELECT count(*)                                      AS s6_rows,
       count(*) FILTER (WHERE n_match = 0)           AS unmatched,
       count(*) FILTER (WHERE n_match > 1)           AS ambiguous,
       count(*) FILTER (WHERE n_match = 1 AND delay_diff) AS value_mismatch
FROM (
  SELECT s6.*, count(b.d) AS n_match,
         bool_or(b.ArrDelay IS DISTINCT FROM s6.ArrDelay) AS delay_diff
  FROM s6 LEFT JOIN b USING (d, c, oc, dc, dep, arr)
  GROUP BY ALL) t;
```

---

## 6. Post-integration checks

**Row counts and fan-out**

- `fact_flight` row count = 6,246,813 (or your documented count after removing cancelled/diverted flights, with that removal reported separately).
- `model_table` row count = `fact_flight` row count. Any increase means a weather or airline join fanned out.

**Key uniqueness**

```sql
SELECT 'airport' t, count(*) - count(DISTINCT airport_code) dup FROM dim_airport
UNION ALL SELECT 'airline', count(*) - count(DISTINCT carrier_code) FROM dim_airline
UNION ALL SELECT 'weather', count(*) - count(DISTINCT (station_key, obs_date)) FROM weather_daily
UNION ALL SELECT 'awd', count(*) - count(DISTINCT (airport_code, obs_date)) FROM airport_weather_daily
UNION ALL SELECT 'flight_nk', count(*) - count(DISTINCT (flight_date, mkt_carrier, flight_no, origin, dest)) FROM fact_flight;
```

**Referential integrity (anti-joins should return 0 rows, or a listed set of known exceptions)**

```sql
SELECT DISTINCT origin FROM fact_flight f LEFT JOIN dim_airport a ON a.airport_code=f.origin WHERE a.airport_code IS NULL;
SELECT DISTINCT dest   FROM fact_flight f LEFT JOIN dim_airport a ON a.airport_code=f.dest   WHERE a.airport_code IS NULL;
SELECT DISTINCT op_carrier FROM fact_flight f LEFT JOIN dim_airline l ON l.carrier_code=f.op_carrier WHERE l.carrier_code IS NULL;
```

**Weather match rates**

- **Origin:** all 18 origin airports should appear in `airport_station_map` for GHCN. List each with station ID and `distance_km`, and look at the list yourself.
- **Non-null rate per variable**, broken down by origin vs destination, year, and source. Origin Tmax should be close to 100%. Destination wind and pressure will be low; report the actual figure.
- **Calendar completeness:** each matched station should have about 1,461 dates. Meteostat has 71,588 rows; 49 × 1,461 = 71,589, so the rows are nearly complete but values may be NULL, as the Augusta rows show. Count non-null values, not rows.
- **Lagged agreement test** from §3. Lag 0 should win.

**Value sanity**

- Ranges: Tmax and Tmin between −45 and 50 °C; precipitation 0–300 mm/day; pressure 950–1060 hPa; wind 0–150 km/h. Any value of 283 °C means the tenths conversion was missed.
- Tmin ≤ Tmax per row, including mixed-source rows.

**Target consistency**

- `ArrDel15 = (ArrDelay >= 15)` for every non-null row. The samples agree: 50 → 1, −8 → 0, 9 → 0.
- `ArrDel15 IS NULL` ⇔ cancelled or diverted. Check that no NULL targets leak into training.

**Spot checks against known events**

- A known snowstorm at a scope airport (e.g. the January 2018 nor'easter at BOS, if BOS is in scope) should show precipitation/snow and a spike in delays.
- The 2020 COVID collapse in flight counts from about April 2020 should be visible in monthly counts.
- Monthly flight counts per origin airport should match the raw BTS file's counts exactly.

**Destination date shift**

- The share of flights with `arr_date_local = flight_date + 1` should be small (a few percent). If you implement the time-zone method, check that it agrees with the simple rule on at least 99.9% of flights.

---

## 7. Functional dependencies in the flight data

### 7.1 Expected FDs

| FD | Expected strength | Use |
|---|---|---|
| `OriginAirportID → Origin` | Should hold strictly within 2018–2021 | Basis for `dim_airport`. Violations indicate IATA code reassignment. |
| `Origin → OriginCityName, OriginState, OriginStateName` | Should hold; may break if BTS relabels a city | Normalize these out of the fact table. |
| `OriginState → OriginStateName` | Strict | Gives the state-code-to-name lookup needed for Meteostat. |
| `OriginCityName → OriginState` | Holds, but the state **can't be parsed from the string** (DCA: "Washington, DC" / VA) | Note this as a data-quality fact in your report. |
| `(Origin, Dest) → Distance` | Near-strict | Violations indicate data errors or route-definition changes. Also a cross-check against haversine distance from OurAirports coordinates (allow about 5%). |
| `(FlightDate, Marketing_Airline_Network, Flight_Number_Marketing_Airline, Origin, Dest) → all other columns` | Candidate key; **verify** (I'm not certain it is strictly unique) | Natural key of `fact_flight`. Any duplicates are either true duplicates or same-number flights on a route twice a day. Add `CRSDepTime` to the key if needed. |
| `(FlightDate, Tail_Number, CRSDepTime) → flight` | Should hold where `Tail_Number` is non-null | An aircraft can't depart twice at once. Violations indicate duplicate rows (e.g. codeshare duplication). |
| `ArrDelay → ArrDel15` | Strict: `ArrDel15 = [ArrDelay ≥ 15]` | Validate the target; recompute it if broken. |
| `Cancelled = 1 → ArrDelay, ArrDel15 IS NULL` | Strict | Filter rule for the training set. |
| `(Origin, Dest) → tz offset`, so `CRSArrTime ≡ CRSDepTime + CRSElapsedTime + Δtz (mod 24h)` | Near-strict | Validates time parsing and the destination arrival-date derivation. |
| GHCN `ID → Latitude, Longitude, Elevation` | Should hold, but the extract repeats them per row, so a station move could break it | Build `dim_station`. Use the most recent coordinates if they vary, and report the variation. |
| Meteostat `station_id → city_name` (daily vs cities table) | Should hold | Consistency check between the two Meteostat files. |
| Src 5 `UniqueCarrier → Airline` | Should hold; check it | If a code has more than one name, choose one deliberately. |
| `Marketing_Airline_Network → Operating_Airline` | Does **not** hold (DL → OO, DL → DL) | Shows you need both carrier columns. |

### 7.2 Checking an FD and using violations

```sql
-- Violations of X -> Y: X values with more than one distinct Y
SELECT Origin, count(DISTINCT OriginCityName) n, list(DISTINCT OriginCityName)
FROM bts GROUP BY Origin HAVING n > 1;

SELECT Origin, Dest, count(DISTINCT Distance) n, list(DISTINCT Distance)
FROM bts GROUP BY Origin, Dest HAVING n > 1;

SELECT count(*) FROM bts
WHERE ArrDelay IS NOT NULL AND ArrDel15 <> CAST(ArrDelay >= 15 AS DOUBLE);
```

Use the FDs in three ways:

1. **Schema design.** FDs that hold justify splitting the data into dimension tables (airport, state, airline), which removes redundancy from 6.2M rows.
2. **Data cleaning.** Each violation is either a real-world change (a city relabel or code reassignment, so keep a time-valid mapping) or an error (fix or drop the rows). Document which.
3. **Integration validation.** The time-arithmetic FD and the distance FD independently confirm that your airport mapping and time parsing are right. The key FDs confirm that no join created duplicates.

---

## Uncertain points to verify

- Whether Meteostat aggregates daily values in local time or UTC. Use the lagged comparison in §3.
- The WMO station identities I stated (72488 = Reno, 74389 being a Maine station, ATL/BOS GHCN IDs). These come from outside knowledge, so check them against a station list.
- Whether `'2400'` occurs in `CRSDepTime`/`CRSArrTime`.
- Whether `(date, carrier, flight number, origin, dest)` is strictly unique in your file.
- How source 6 was produced and why it has about 1.09M fewer rows.

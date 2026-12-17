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

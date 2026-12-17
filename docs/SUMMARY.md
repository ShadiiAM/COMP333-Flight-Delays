# Phase 1 summary: what we did

COMP 333 · Predicting flight delays from weather conditions

*This page describes Phase 1 and its model. The final, LLM-assisted pipeline and its results are in the [main README](../README.md).*

## 1. Task
Binary classification: predict whether a US domestic flight **arrives 15 minutes or more late** (the official BTS `ArrDel15` definition) from its schedule, airline, route and the day's weather at the departure and arrival airports. Only information known before departure is used as model input.

**Scope:** flights from 2018-01-01 to 2021-12-31 departing 15 US cities / **18 airports** (Atlanta, Denver, Washington DC (DCA, IAD), Phoenix (PHX, AZA), Boston, Salt Lake City, Nashville, Austin, Sacramento, Honolulu, Indianapolis, Columbus (CMH, LCK), Hartford, Boise, Richmond), to 296 destination airports. The scope is the set of cities covered by both weather sources; it is applied when the flights are loaded (`sql/pipeline/01_raw.sql`), while the full national data stays on disk.

**Why these 15 cities.** The choice follows from weather-data availability. Wind, pressure and snow depth exist only in Meteostat, which covers 49 US cities (mostly state capitals); airport-station temperature and precipitation come from NOAA GHCN, which ends in 2021. Only cities covered by both sources in 2018-2021 can give every flight the same complete weather inputs. Of the 33 such cities with departing flights, the 15 with the most departures were kept (over 90 % of those cities' departures; the rest are small airports such as Cheyenne, Helena and Santa Fe). They include major hubs (Atlanta, Denver, Phoenix, Boston, Washington DC) and very different climates: snowy (Denver, Boston, Salt Lake City, Hartford, Boise, Indianapolis, Columbus), desert (Phoenix), humid subtropical (Atlanta, Austin, Nashville, Richmond), Pacific (Sacramento) and tropical (Honolulu). **Limitation:** some of the largest hubs (Chicago, Dallas/Fort Worth, New York, Los Angeles) have no Meteostat weather, so the results describe these 18 airports rather than the whole US; NOAA's full station data would allow extending the scope.

## 2. Data collected (6 sources, 56 files, ≈ 11.1 GB, 271.6 M rows)

| Source | Used for |
|---|---|
| BTS On-Time Performance, Marketing Carrier, 2018-2021 (48 monthly files) | Flight table: every flight incl. cancellations and diversions |
| Kaggle "Flight Delay" | Record linkage only (a filtered copy of BTS) |
| Kaggle "Global Daily Climate" (Meteostat) | Wind, pressure, snow depth (+ temperature/precipitation fallback) |
| Kaggle "Weather Dataset (US)" (NOAA GHCN-Daily) | Temperature and precipitation at airport weather stations |
| OurAirports | Airport names and coordinates |
| Kaggle "Flight Delay and Causes" | Airline names |

## 3. Pipeline
`scripts/build_db.py` builds one DuckDB database in three layers (also exported as Delta Lake tables) and checks it with 16 automated tests:
- **Raw:** each source loaded as-is, filtered to the scope.
- **Clean:** airports, cities, weather stations and airlines as dimension tables with primary/foreign keys; one resolved weather record per airport per day; cleaned flights with a status (completed / cancelled / diverted); record-linkage tables.
- **Features:** one model-ready row per completed flight (6,098,083 rows, 16.3 % delayed).

## 4. Data integration
- Flights joined to airports by IATA code, airports to their nearest airport weather station by distance (all main airports within 2.4 km), cities to Meteostat by city and state.
- State names (Meteostat) mapped to state codes (BTS); city names matched on name **and** state, because name-only matching gives 8 wrong matches out of 40 (Springfield, Columbia, Jackson, ...).
- GHCN values converted from tenths of °C / mm.
- The two weather sources compared day by day (826 conflicting airport-days); rule: airport station first, Meteostat as fallback.
- Missing airline names added (Spirit, Allegiant, Virgin America).
- Record linkage: all 5,159,718 Kaggle rows found in BTS, showing the Kaggle copy dropped every cancelled and diverted flight and every flight 1-14 min late. "Flight Delay and Causes" shown to be 2008 data relabelled as 2019.
- Functional dependencies verified with SQL and discovered with Desbordante (e.g. `Origin → OriginCityName`, `ArrDelay → ArrDel15`; violations explained: multi-airport cities, re-measured route distances, `#N/A` placeholders).

## 5. Data preparation
- **Missing values:** cancelled/diverted flights kept but without a target; delay-cause columns NULL on on-time flights set to 0; 75 missing arrival delays recovered from the time arithmetic; disguised `#N/A` converted to NULL; weather gaps filled by source fallback, short-gap interpolation, monthly averages, or rule-based zero snow depth, each value labelled with how it was obtained; columns that are (almost) always empty dropped.
- **Outliers:** IQR and z-score checks (IQR is unsuitable for skewed delays), per-airport weather z-scores, an Isolation Forest on daily weather; extreme but real values kept and flagged.
- **Errors fixed:** 6 scheduled durations one day too long repaired from the time arithmetic; 5 impossible schedules replaced by the route median; 184 flights with contradictory times excluded from the model table; one corrupted record in the official BTS file read safely.
- **Transformations:** HHMM text times to hour/minute, unit conversion, cyclic encoding of hour and month, binary target, redundant columns dropped, post-flight columns excluded (leakage).
- All preparation steps implemented twice, in SQL and in pandas (`notebooks/d_preparation_pandas.ipynb`), with identical results.

## 6. Model
`scripts/train_model.py`, split by time: train 2018-2019, tune on Jan-Jun 2021, test on Jul-Dec 2021, 2020 (COVID-19) evaluated separately.

**Data used (15 cities / 18 airports, 2018-2021)**

| Stage | Flights |
|---|---:|
| All BTS flights departing the 15 cities | 6,246,813 |
| minus cancelled (134,235) and diverted (14,311): no arrival delay to predict | 6,098,267 |
| minus 184 flights with contradictory or missing times = model table | **6,098,083** |

| Split | Period | Flights | Delayed |
|---|---|---:|---:|
| Training | 2018-2019 | **3,545,263** | 18.2 % |
| Validation (tuning) | Jan-Jun 2021 | 635,323 | 13.6 % |
| Test (reported scores) | Jul-Dec 2021 | 821,188 | 19.4 % |
| Stress test (COVID-19) | 2020 | 1,096,309 | 9.4 % |

Each flight has **30 inputs** (13 schedule/route, 17 weather), so the model learned from about 106 million values. Weather comes from **26,298 daily records** (18 airports × 1,461 days), built from 71,588 Meteostat city-days and 1,842,870 GHCN station-days; each flight is matched to its departure airport's record for that date, and to its destination's record when the destination is one of the 18 airports.

| Model (test set) | ROC-AUC | PR-AUC |
|---|---:|---:|
| Logistic regression | 0.647 | 0.292 |
| LightGBM, schedule only | 0.642 | 0.294 |
| **LightGBM, schedule + weather** (main model) | **0.667** | **0.326** |
| XGBoost, schedule + weather | 0.667 | 0.324 |

**How to read the scores**
- **ROC-AUC:** if you take one random delayed flight and one random on-time flight, the probability that the model gives the delayed one the higher delay risk. 0.5 is a coin flip, 1.0 is perfect; 0.667 means the model ranks such a pair correctly about 2 times out of 3. Used to compare models.
- **PR-AUC:** focuses on the delayed flights only, combining *precision* (of the flights flagged as delayed, how many really were) and *recall* (of all delayed flights, how many were caught). Guessing scores the share of delayed flights (about 0.18 on the test set), so 0.326 is about 1.8 times better than guessing. It matters here because only about 1 flight in 6 is delayed, and with such imbalance ROC-AUC alone can look better than the model really is.

**Weather adds +0.025 ROC-AUC** (+0.029 on bad-weather days). Delay rate on the data: 16.3 % overall, 27.4 % on days with heavy precipitation. Full results: `report/model/model_results.md`.

## 7. Web app
Streamlit app (`uv run streamlit run app/app.py`) with three pages:
- **Predict:** choose airport, destination, airline, date and time; real weather filled in for 2018-2021, sliders for what-if scenarios; shows the delay probability and the factors behind it.
- **Explore:** delay rates by weather condition, month and hour, per airport.
- **Model:** scores, the with/without-weather comparison, curves, calibration, feature importance.

Light and dark theme, one accent colour, Geist font, following the design-taste guidelines.

## 8. Deliverables in the repository

| | |
|---|---|
| Phase 1 report draft | `report/phase1_report.md` |
| Query results behind the report | `report/analysis/*.md` |
| Model results | `report/model/model_results.md` |
| ERD and figures | `figures/` |
| Pipeline, analysis and model code | `sql/`, `scripts/`, `src/flightdelay/` |
| Notebook | `notebooks/d_preparation_pandas.ipynb` |
| Web app | `app/` |
| Tests | `tests/` |

**Possible extension:** more departure airports using NOAA's full station data (adds snowfall, gusts, fog and thunderstorm indicators).

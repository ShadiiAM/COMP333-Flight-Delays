I am a university student building a data science pipeline for a course project. I need your help with the **data cleaning** stage. Integration is done; nothing has been cleaned yet.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs may only use information known before departure: schedule, airline, route, and the day's weather at the origin airport and (when the destination is one of the 18 scoped airports) the destination airport.

**How every change will be measured.**
- Time split: train on 2018-2019, validation = Jan-Jun 2021, test = Jul-Dec 2021 (2020 is not used for training).
- The validation and test flights are fixed (821,188 test flights, 19.4 % delayed) and identical for every experiment. Cleaning may change the *training* rows and the *feature values*, but not which test flights are scored or their labels.
- Model: LightGBM (gradient-boosted trees; handles missing values natively), fixed hyperparameters, early stopping on validation, decision threshold chosen on validation to maximise F1.
- Main metric: F1 of the "delayed" class on the test set.
- **Baseline** (integrated raw data, only the pre-departure columns kept, no cleaning at all): test F1 = 0.3539, test ROC-AUC = 0.6654. Training rows: every 2018-2019 flight with a non-null `ArrDel15`.

**Current integrated table (per flight).**
- BTS pre-departure columns: date parts, marketing and operating airline codes, flight numbers, `Tail_Number`, origin/destination airport codes, IDs, city and state names, `CRSDepTime`/`CRSArrTime` (text 'HHMM'), departure/arrival time blocks, `CRSElapsedTime`, `Distance`, `DistanceGroup`, plus the constant columns `Flights` and `Duplicate`.
- Target `ArrDel15`; also available for cleaning rules only (never as inputs): `Cancelled`, `Diverted`, `DepDelay`, `ArrDelay`, `ActualElapsedTime`.
- Weather for the origin airport (and the destination when in scope), from both sources side by side, as stored: GHCN `TMAX`, `TMIN`, `PRCP`, `EVAP`; Meteostat `season`, `avg_temp_c`, `min_temp_c`, `max_temp_c`, `precipitation_mm`, `snow_depth_mm`, `avg_wind_dir_deg`, `avg_wind_speed_kmh`, `peak_wind_gust_kmh`, `avg_sea_level_pres_hpa`, `sunshine_total_min`.

The data-quality facts are in the data context below.

**Please answer:**
1. List the cleaning steps you recommend, in priority order. For each: what exactly to do, why, and whether it applies to training rows only or to all rows (feature values).
2. How should missing values be handled for each weather variable and source, given that the model is LightGBM? When is imputation worth it, and when is it better to leave NaN?
3. What should be done with the rows whose time columns are inconsistent, the rows with a missing `ArrDelay`, and the extreme delays?
4. How should the two weather sources be combined (or kept separate) at this stage?
5. Which columns should be dropped at the cleaning stage, and why?
6. Which pitfalls could make the cleaning *leak* information from the validation/test period, or make the comparison against the baseline unfair? How would you avoid them?
7. For each step, predict whether it will raise, lower or not change the test F1, and roughly by how much.

Answer in Markdown, with pandas snippets where they help. Be concrete and say when you are unsure.

---

# Data context for the cleaning stage

Produced by `scripts/prompt_context.py` from the integrated raw data (flights joined to weather; nothing cleaned). Scope: 6,246,813 BTS flights departing 18 airports, 2018-2021; weather for those 18 airports, 26,298 airport-days (18 x 1,461).

## Flights: target and status

| status | flights | with_ArrDel15 | with_ArrDelay | with_DepDelay | with_ActualElapsedTime |
|---|---|---|---|---|---|
| completed | 6098267 | 6098186 | 6098186 | 6098141 | 6098266 |
| cancelled | 134235 | 0 | 0 | 2727 | 0 |
| diverted | 14311 | 0 | 0 | 14310 | 0 |

## Flights: nulls in the pre-departure columns (only columns with nulls shown)

| col | nulls |
|---|---|
| Tail_Number | 50233 |
| CRSElapsedTime | 2 |
| CRSDepTime | 0 |
| Distance | 0 |

## Flights: time arithmetic

For a completed flight the columns should satisfy `ArrDelay - DepDelay = ActualElapsedTime - CRSElapsedTime` (gap = 0).

| check_ | n |
|---|---|
| completed flights | 6098267 |
| ArrDelay NULL but DepDelay, ActualElapsedTime, CRSElapsedTime present | 75 |
| ArrDelay and DepDelay both NULL | 5 |
| gap = 0 | 6097881 |
| \|gap\| = 1440 exactly (one day) | 6 |
| other non-zero gap | 178 |
| CRSElapsedTime <= 0 or NULL (all flights) | 5 |

## Flights: arrival delay distribution (completed flights, minutes)

| min | p01 | median | p99 | max | over_24h | under_minus_2h |
|---|---|---|---|---|---|---|
| -233.0 | -36.0 | -7.0 | 171.0 | 2965.0 | 108 | 3 |

## Weather, GHCN-Daily at each airport's matched station (values as stored: tenths of degC / mm)

| airport_days | tmax_null_pct | tmin_null_pct | prcp_null_pct | evap_null_pct | tmax_min | tmax_max | tmin_min | prcp_max |
|---|---|---|---|---|---|---|---|---|
| 26298 | 0.01 | 0.02 | 0.06 | 100.0 | -171 | 539 | -266 | 2012 |

## Weather, Meteostat city station: null % per city (2018-2021)

| city_key | days | avg_temp | max_temp | precip | snow_depth | wind_speed | pressure | gust | sunshine |
|---|---|---|---|---|---|---|---|---|---|
| Atlanta, GA | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 100.0 | 100.0 |
| Austin, TX | 1461 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 4.7 | 100.0 | 100.0 |
| Boise, ID | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 100.0 | 100.0 |
| Boston, MA | 1461 | 0.0 | 0.0 | 0.0 | 99.3 | 0.0 | 1.8 | 100.0 | 100.0 |
| Columbus, OH | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | 100.0 | 100.0 |
| Denver, CO | 1461 | 14.0 | 0.0 | 0.0 | 0.0 | 14.0 | 14.0 | 100.0 | 100.0 |
| Hartford, CT | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.8 | 100.0 | 100.0 |
| Honolulu, HI | 1461 | 0.0 | 0.0 | 0.0 | 99.9 | 0.0 | 1.2 | 100.0 | 100.0 |
| Indianapolis, IN | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 100.0 | 100.0 |
| Nashville, TN | 1461 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 2.5 | 100.0 | 99.1 |
| Phoenix, AZ | 1461 | 0.0 | 0.0 | 0.0 | 7.3 | 0.0 | 0.3 | 100.0 | 100.0 |
| Richmond, VA | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.4 | 100.0 | 99.9 |
| Sacramento, CA | 1461 | 0.0 | 0.0 | 0.0 | 16.9 | 0.0 | 15.0 | 100.0 | 100.0 |
| Salt Lake City, UT | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 100.0 | 100.0 |
| Washington, DC | 1461 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.3 | 100.0 | 100.0 |

## Weather, Meteostat value ranges (15 scoped cities)

| min_temp_min | max_temp_max | precip_max | snow_depth_max | wind_max | pres_min | pres_max |
|---|---|---|---|---|---|---|
| -24.3 | 47.8 | 201.2 | 360.0 | 61.2 | 983.9 | 1043.4 |

## Weather, the two sources on the same airport-day (GHCN converted to degC / mm)

| airport_days | tmax_missing_in_both | prcp_missing_in_both | tmax_differs_over_5c | prcp_differs_over_10mm | mean_abs_tmax_diff_c |
|---|---|---|---|---|---|
| 26298 | 0 | 1 | 384 | 196 | 0.35 |

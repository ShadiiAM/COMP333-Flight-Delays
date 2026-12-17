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

{{CONTEXT}}

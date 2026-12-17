Another AI assistant was given the question below and produced the answer that follows it. Act as a critical reviewer.

1. Which of its recommendations are correct and important?
2. Which are wrong, risky or unsupported by the data shown in the question? Explain why, citing the data where possible.
3. What important points did it miss?
4. If you had to merge its answer with your own best judgment, what would the final recommendation be (short list)?

Answer from your own knowledge and the material below only. Answer in Markdown.

=== QUESTION GIVEN TO THE OTHER ASSISTANT ===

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

=== THE OTHER ASSISTANT'S ANSWER ===

# Data cleaning plan: ArrDel15 flight-delay pipeline

**Short version:** Most of the row-level problems in your data affect less than 0.01 % of training rows, so they will barely move F1. The cleaning steps that can actually matter are:

- column types (`CRSDepTime` stored as text),
- dropping columns that cannot generalise from 2018-19 to 2021 (`Year`, `Tail_Number`, raw IDs),
- consistent categorical encoding,
- getting the weather units right before combining the two sources.

If cleaning alone moves test F1 by more than about +0.01, suspect a leak before celebrating.

Two findings in your data context need attention first:

1. **GHCN `PRCP` is in tenths of mm, not mm.** `prcp_max = 2012` would be 2 m of rain in one day. As tenths of mm it is 201.2 mm, which exactly matches Meteostat's `precip_max = 201.2`. The "values as stored: tenths of degC / mm" label is misleading for PRCP. The data behaves like raw GHCN (tenths of mm).
2. **GHCN `tmax_max = 539` (53.9 °C) is implausible** at any of these 18 airports. Phoenix's all-time record is 50 °C, and Meteostat's maximum is 47.8 °C. Treat it as an error.

---

## 1. Cleaning steps in priority order

| # | Step | Applies to | Why |
|---|---|---|---|
| 0 | **Freeze the split.** Build the train/val/test masks once and assert the test set has 821,188 rows and 19.4 % positives after every step. | all (guard) | Makes it impossible to accidentally change the scored set. |
| 1 | **Fix types.** Parse `CRSDepTime`/`CRSArrTime` from 'HHMM' text to minutes after midnight ('2400' → 0, zero-pad '5' → '0005'). Cast airline, airport and time-block columns to `pd.Categorical`, with categories fixed from training data. | all (feature values) | Text times become either a ~1,400-level categorical or garbage. Minutes give the tree a usable ordered feature. |
| 2 | **Drop constant, redundant, non-transferable and outcome columns** (full list in section 5): `Year`, `Tail_Number`, raw IDs, `Flights`, `Duplicate`, `EVAP`, gust, sunshine, and all outcome columns. | all | Removes overfitting surfaces and columns that leak outcomes. |
| 3 | **Clean the weather on the airport-day table (26,298 rows), then re-join** for origin and destination. Steps: unit conversion, plausibility bounds, structural zeros for snow, `avg_temp` from min/max. | all (feature values) | Fixing it once on 26k rows is simpler and less error-prone than fixing it on 6.2M flight rows. |
| 4 | **Combine sources:** use GHCN as primary for TMAX, TMIN and PRCP, fill gaps from Meteostat, and keep the Meteostat-only variables. | all | GHCN comes from the airport's own station. See section 4. |
| 5 | **Invalid schedule values:** `CRSElapsedTime <= 0` or null (5 flights) → NaN. | all | These are impossible values. LightGBM handles NaN natively. |
| 6 | **Training-label hygiene:** check that `ArrDel15 == (ArrDelay >= 15)`, drop training rows with inconsistent time arithmetic whose label is ambiguous, and optionally recover the 75 reconstructable labels. | **training only** | Removes label noise. Test labels must never be touched. |
| 7 | **Duplicate check:** look for duplicates on (date, carrier, flight number, origin, destination) within training and drop exact duplicates. | training only | `Duplicate` is constant, but verify it rather than trust it. |
| 8 | **Keep extreme delays.** | – | They are real positives, and the target is binary. |

```python
import numpy as np, pandas as pd

d = df["FlightDate"] = pd.to_datetime(df["FlightDate"])
is_train = d.dt.year.isin([2018, 2019]) & df["ArrDel15"].notna()
is_val   = (d >= "2021-01-01") & (d < "2021-07-01") & df["ArrDel15"].notna()
is_test  = (d >= "2021-07-01") & (d <= "2021-12-31") & df["ArrDel15"].notna()

def check_test(df):
    t = df.loc[is_test, "ArrDel15"]
    assert len(t) == 821_188 and abs(t.mean() - 0.194) < 0.0005

def hhmm_to_min(s):
    s = s.astype("string").str.strip().str.zfill(4)
    h = pd.to_numeric(s.str[:2], errors="coerce")
    m = pd.to_numeric(s.str[2:], errors="coerce")
    out = (h * 60 + m).where(h.between(0, 24) & m.between(0, 59))
    return out.replace(1440, 0)

for c in ["CRSDepTime", "CRSArrTime"]:
    df[c + "_min"] = hhmm_to_min(df[c])

# categories fitted on TRAIN only; unseen 2021 levels -> NaN
cat_cols = ["Marketing_Airline_Network", "Operating_Airline", "Origin", "Dest",
            "DepTimeBlk", "ArrTimeBlk"]          # adapt to your names
for c in cat_cols:
    cats = pd.Index(df.loc[is_train, c].dropna().unique()).sort_values()
    df[c] = pd.Categorical(df[c], categories=cats)

df.loc[~(df["CRSElapsedTime"] > 0), "CRSElapsedTime"] = np.nan
```

---

## 2. Missing weather values with LightGBM

**General rule:** LightGBM learns, at each split, which side NaN should go to. Imputing with a mean or median usually adds nothing, and can hurt because it places "unknown" in the middle of real values.

Impute only when one of these is true:

- you can recover the **true value** (from the other source, or by a physical identity),
- the missingness is **structural** (the value is known to be 0),
- the missingness pattern **differs between 2018-19 and 2021**. In that case the NaN branch learned on training data means something different at test time.

Check that last condition before deciding anything:

```python
w["year"] = w["date"].dt.year
print(w.groupby("year")[["avg_temp_c", "avg_sea_level_pres_hpa", "avg_wind_speed_kmh"]]
        .apply(lambda g: g.isna().mean().round(3)))
```

| Variable | Source | Missingness | Action |
|---|---|---|---|
| TMAX / TMIN | GHCN | 0.01-0.02 % | Convert ÷10 to °C. Set values outside a physical range (e.g. TMAX > 50 or < -40) to NaN. Fill from Meteostat max/min temp. |
| PRCP | GHCN | 0.06 % | Convert ÷10 to mm. Fill from Meteostat precipitation (only 1 day is missing in both). |
| EVAP | GHCN | 100 % | Drop. |
| avg_temp_c | Meteostat | 14 % Denver, 0.5 % Austin | Impute `(min+max)/2`. Max temp is never null, so this is near-exact. Worth doing. |
| max/min temp, precip | Meteostat | ≈0 | Used only as fallback for GHCN. |
| snow_depth_mm | Meteostat | Honolulu 99.9 %, Boston 99.3 %, Sacramento 16.9 %, Phoenix 7.3 % | **Fill 0** for Honolulu, Phoenix and Sacramento (snow is physically absent). **Leave NaN for Boston**, where it snows and the station simply doesn't report. Do not fill Boston with 0. |
| wind speed / direction | Meteostat | 14 % Denver | Leave NaN. Optionally convert direction to sin/cos (feature engineering rather than cleaning). |
| pressure | Meteostat | 0.3-15 % | Leave NaN. If one city's gap falls entirely in 2021, consider dropping pressure, or accept that it is noisy for that city. |
| peak gust | Meteostat | 100 % | Drop. |
| sunshine | Meteostat | ≥ 99.1 % | Drop. |
| **destination weather** | both | NaN whenever the destination is outside the 18 airports (most flights) | **Leave NaN, never impute.** This missingness is informative and structural. A mean-filled destination temperature would be a fabricated value. |

The plausibility bounds above are physical constants, not statistics fitted to data, so they leak nothing.

```python
w = weather.copy()                     # one row per (airport, date)
w["tmax_g"] = w["TMAX"] / 10
w["tmin_g"] = w["TMIN"] / 10
w["prcp_g"] = w["PRCP"] / 10           # tenths of mm -> mm (see note at top)
w.loc[~w["tmax_g"].between(-40, 50), "tmax_g"] = np.nan
w.loc[~w["tmin_g"].between(-45, 40), "tmin_g"] = np.nan
w.loc[~w["prcp_g"].between(0, 400), "prcp_g"] = np.nan

w["tmax"] = w["tmax_g"].fillna(w["max_temp_c"])
w["tmin"] = w["tmin_g"].fillna(w["min_temp_c"])
w["prcp"] = w["prcp_g"].fillna(w["precipitation_mm"])
w["avg_temp_c"] = w["avg_temp_c"].fillna((w["min_temp_c"] + w["max_temp_c"]) / 2)

no_snow = w["city_key"].isin(["Honolulu, HI", "Phoenix, AZ", "Sacramento, CA"])
w.loc[no_snow, "snow_depth_mm"] = w.loc[no_snow, "snow_depth_mm"].fillna(0)

w = w.drop(columns=["TMAX", "TMIN", "PRCP", "EVAP", "tmax_g", "tmin_g", "prcp_g",
                    "max_temp_c", "min_temp_c", "precipitation_mm",
                    "peak_wind_gust_kmh", "sunshine_total_min", "season"])
# then join twice: on (Origin, date) with prefix "o_", on (Dest, date) with prefix "d_"
```

Avoid `bfill` and centered interpolation across days. Filling day *t* from day *t+1* uses the future. It is a small leak, but an easy one to avoid: use the other source or `ffill` instead.

---

## 3. Inconsistent time columns, missing ArrDelay, extreme delays

The baseline already trains only on rows with non-null `ArrDel15`. Cancelled and diverted flights are therefore already out of both training and test. Keep it that way: relabelling diversions as "delayed" would change the task definition.

**Missing `ArrDelay` (81 completed flights).** All 81 also lack `ArrDel15`.

- For the 75 rows where DepDelay, ActualElapsedTime and CRSElapsedTime are present, you *can* reconstruct `ArrDelay = DepDelay + ActualElapsedTime − CRSElapsedTime` and add them to training. Do this **only if they fall in 2018-19**.
- The remaining 6 have no usable information; leave them out.
- Expected effect: none (75 rows out of millions). It is a nice demonstration in a report, not a performance lever.
- Never add reconstructed rows to val/test. That would change the fixed scored set.

**Inconsistent time arithmetic (6 + 178 rows).**

- *|gap| = 1440 (6 rows):* almost certainly a midnight rollover in one of the elapsed-time fields. ArrDelay is probably correct (none of these show up as −1440 delays). Keep them.
- *Other non-zero gaps (178 rows):* in training, keep the row only if both ways of computing the arrival delay agree on which side of 15 minutes the flight falls. If they disagree, the label is ambiguous, so drop it. In val/test, do nothing.

```python
gap = (df["ArrDelay"] - df["DepDelay"]) - (df["ActualElapsedTime"] - df["CRSElapsedTime"])
alt = df["DepDelay"] + df["ActualElapsedTime"] - df["CRSElapsedTime"]
ambiguous = gap.notna() & (gap != 0) & (gap.abs() != 1440) & \
            ((df["ArrDelay"] >= 15) != (alt >= 15))
label_mismatch = df["ArrDel15"].notna() & (df["ArrDel15"] != (df["ArrDelay"] >= 15))
drop_train = is_train & (ambiguous | label_mismatch)
print(drop_train.sum())
df = df[~drop_train]
check_test(df)
```

**Extreme delays (108 over 24 h, max 2,965 min).** Keep them. They are genuine positives (overnight irregular operations), and `ArrDel15 = 1` is correct no matter how large the delay is. ArrDelay is not an input, so clipping or winsorising it does nothing. Dropping these rows would remove real hard positives.

**Extreme early arrivals (3 rows under −2 h, min −233).** These are physically implausible unless the schedule itself is wrong, in which case the `CRSElapsedTime` feature is wrong too. Drop them from training if they also have a non-zero gap; otherwise it doesn't matter. Either way the effect is negligible.

---

## 4. Combining the two weather sources

The sources agree closely: mean |ΔTMAX| is 0.35 °C, and only 1 airport-day is missing PRCP in both. Recommendations:

- **Primary source GHCN, fallback Meteostat** for TMAX, TMIN and PRCP (coalesce, as in the snippet above). GHCN is the airport's own station. Meteostat is a city station, and 18 airports map onto only 15 cities, so some airports share a city station.
- **Do not keep both copies of the same variable.** Trees tolerate redundancy, but two near-identical noisy versions let the model split on noise, and they bloat the feature set for no gain.
- **Keep the Meteostat-only variables:** avg temperature, snow depth, wind speed and direction, pressure.
- **Investigate the 384 days with TMAX differing by more than 5 °C and the 196 with PRCP differing by more than 10 mm.** I'm unsure of the cause. Possible explanations:
  - (a) the airports that share a city station (real spatial difference),
  - (b) a day-boundary offset (GHCN observation day vs. Meteostat local or UTC day),
  - (c) bad values such as the 53.9 °C.

  A quick test: correlate GHCN with Meteostat shifted by −1, 0 and +1 days, per airport. If a shift fits better for some airport, that is an alignment bug to fix in integration.

  ```python
  for k in (-1, 0, 1):
      s = w.groupby("Airport")["max_temp_c"].shift(k)
      print(k, (w["tmax"] - s).abs().groupby(w["Airport"]).mean().round(2).to_dict())
  ```

---

## 5. Columns to drop

| Column(s) | Reason |
|---|---|
| `Flights`, `Duplicate` | Constant. Verify with `nunique()` on the training rows first. |
| `EVAP`, `peak_wind_gust_kmh`, `sunshine_total_min` | 100 % or nearly 100 % null. |
| `Cancelled`, `Diverted`, `DepDelay`, `ArrDelay`, `ActualElapsedTime` | Outcomes, not pre-departure information. Move them to a separate audit frame after cleaning. |
| `Year` | Train has only 2018 and 2019, test is 2021. The tree just routes every test row down the "2019" branch, learning year-specific effects that don't transfer. Dropping it is a legitimate cleaning decision. `Quarter` is also redundant with `Month`. |
| raw `FlightDate` | Keep month, day of month and day of week instead. |
| `season` (Meteostat) | A string that is fully determined by the month. |
| `Tail_Number` | Thousands of levels, 50k nulls, and fleets change between 2019 and 2021, so per-aircraft effects don't transfer. It is also debatable whether it is truly known before departure, since BTS records the aircraft that actually flew. Derived features (e.g. legs flown earlier that day by the same tail) belong in feature engineering, if at all. |
| `*AirportID`, `*AirportSeqID`, `*CityMarketID`, `*CityName`, `*StateFips`, `*StateName`, `*Wac` | 1:1 with the airport code, or coarser. Keep `Origin`/`Dest` codes. `DestState` is optionally useful for rare destinations. |
| Duplicate airline codes (`DOT_ID_*`, `IATA_Code_*`) | Keep one code each for the marketing and operating airline. Keep both of those, because they differ for regional carriers. |
| `DistanceGroup` | A binning of `Distance`. Harmless, but redundant. |
| text `CRSDepTime`/`CRSArrTime` | Replaced by the minute versions. Time blocks are redundant too, but harmless. |
| Flight numbers | **Unsure.** As a categorical they are overfitting bait. As a numeric they weakly encode mainline vs. regional number ranges. I'd drop them, or keep them numeric only, and let an experiment decide. |

---

## 6. Leakage and fairness pitfalls

1. **Filtering rows globally.** Any `df = df[cond]` that is not restricted to `is_train` can silently drop val/test rows. Call `check_test()` after every step.
2. **Fitting statistics on all years.** Imputation means, outlier quantiles and category vocabularies must come from 2018-19 only. Physical bounds are fine because they aren't fitted.
3. **Touching test labels.** Reconstructing `ArrDel15` or "correcting" labels in 2021 changes the benchmark itself.
4. **Using outcome columns to edit test features.** For example, setting a test row's `CRSElapsedTime` from `ActualElapsedTime`. Outcome columns may only drive training-row decisions.
5. **Temporal fills.** `bfill`, centered rolling windows and interpolation across days borrow the future. Same-day weather is allowed by your task definition. Note that daily precipitation includes hours after departure, which is a known, accepted approximation of a forecast.
6. **Categorical code drift.** If 2021 is encoded with a different category→code mapping than training, results are wrong without any error being raised. Use fixed `pd.Categorical` categories, as shown in section 1.
7. **Fair comparison.** Use the same hyperparameters, seed, early-stopping rule and threshold procedure, change one step at a time, and log the training row count each time. Because effects will be around 0.001, estimate the noise floor first: retrain the baseline with 3-5 different `seed`/`bagging_seed` values, or on a random 99.99 % subset of the training rows. Then only report gains larger than that spread.
8. **Selection on test.** Decide which cleaning steps to keep using **validation** F1, not test F1. Otherwise the test set stops being a held-out estimate.

---

## 7. Predicted effect on test F1 (baseline 0.3539)

These are educated guesses. My largest uncertainty is how the baseline encoded the text and categorical columns.

| Step | Direction | Rough size | Confidence |
|---|---|---|---|
| 0 Freeze split | none | 0 | high |
| 1 Times to minutes, fixed categoricals | up | +0.002 to +0.01 if the baseline treated times as text categories; ~0 if they were already numeric | medium |
| 2 Drop `Year`, `Tail_Number`, IDs, constants | up or flat | −0.002 to +0.005 (mainly from `Tail_Number` and `Year`) | low-medium |
| 3 Weather units and outliers | flat | ±0.001 (trees ignore scaling; only a handful of bad values) | high |
| 3 `avg_temp` imputation, snow zeros | flat | ±0.001 | high |
| 4 Coalesce sources, drop duplicates | flat | 0 to +0.002 | medium |
| 5 `CRSElapsedTime` fixes | none | ~0 (5 rows) | high |
| 6 Label hygiene (≤ ~200 rows) | none | ~0 | high |
| 6 Recover 75 labels | none | ~0 | high |
| 7 Dedup | none, unless real duplicates exist | ~0 | medium |
| 8 Keep extremes | none (vs. dropping them: tiny loss) | 0 | high |

**Overall expectation:** test F1 of roughly 0.354-0.365, with ROC-AUC moving by less than 0.01. The real limitation is the shift from 2018-19 to 2021, which no amount of cleaning fixes. Bigger gains will come from feature engineering (hour of day, holidays, route-level history computed from training only, weather interactions) and possibly class weighting. If cleaning alone gives more than +0.01, audit for one of the leaks in section 6 before reporting it.

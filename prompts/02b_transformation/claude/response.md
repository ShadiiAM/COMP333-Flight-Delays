# Data transformation plan for the LightGBM ArrDel15 model

## 0. Context

- **The ceiling is modest.** With daily weather and schedule-only inputs, F1 for this task usually sits around 0.35–0.40. Expect gains of a few thousandths per transformation, not tenths.
- **Measure the noise floor before crediting any change.** Re-run the cleaned pipeline with 3–5 different `seed` / `bagging_seed` values (and the same features) and record the spread of test F1. If it is ±0.002, a +0.001 "gain" means nothing. Apply one transformation at a time.
- **The base rate shifts between validation and test (13.6% → 19.4%).** The threshold is tuned on a low-delay period and applied to a high-delay period. That will probably move F1 more than any single feature. You can't change the protocol, but features that let the model *explain* the shift (month, holidays, summer convective weather, congestion) also make the validation-chosen threshold transfer better.

---

## 1. Recommended transformations, in priority order

| # | Transformation | Columns | Why it helps a GBDT specifically |
|---|---|---|---|
| 1 | Make train/val/test categoricals share one `CategoricalDtype` (a correctness check) | all `category` columns, plus `dest_snow_unknown` (object) | LightGBM uses pandas category **codes**. If val/test were categorised separately, code 17 can mean different airports. LightGBM's pandas path normally re-aligns via `pandas_categorical`, but verify it. `object` dtype columns raise an error or get dropped. |
| 2 | Parse `CRSDepTime`/`CRSArrTime` from 'HHMM' text into minutes-since-midnight (numeric) | `CRSDepTime`, `CRSArrTime` (replaced) | Right now they are 1252/1400-level *unordered* categoricals. The tree can't say "after 17:00". It must group levels by gradient statistics, which overfits and wastes splits. As numbers, one split captures "late-day flights accumulate delay". |
| 3 | Re-encode `Tail_Number` (6380 levels) as frequency plus aircraft-rotation features (see Q2/Q3) | `Tail_Number` (replaced) | Native categorical splits on 6k levels memorise individual aircraft. Many 2018–19 tails were retired by 2021 (COVID fleet retirements) and many 2021 tails are unseen. Pure overfit, poor transfer. |
| 4 | Aircraft rotation features: leg-of-day, scheduled turnaround | new, from `Tail_Number` plus schedule | Delay propagation is the strongest known delay mechanism. The model can't reconstruct it from a single row. |
| 5 | Congestion counts (scheduled departures per origin per hour/day) | new | Schedule load cannot be derived per row by a tree. |
| 6 | Calendar: real date, holiday distance, day of year | new from `Year/Month/DayofMonth` | Holiday peaks (July 4, Thanksgiving, Christmas) fall inside the test period. A tree can't detect "3 days before Thanksgiving" from Month/DayofMonth with reasonable depth. |
| 7 | Overnight flag and time-zone offset | new | See Q4. |
| 8 | Route categorical (`Origin_Dest`) with smoothed out-of-fold target encoding | new | Interaction of two categoricals that the tree would otherwise need two levels of splits to express. |
| 9 | Weather interactions (frozen precipitation, worst of origin/dest, anomaly versus climatology) | new | Monotone thresholds are useless for trees; *interactions* and *airport-relative* values are not. |
| 10 | Circular encoding of wind direction (sin/cos) | `*_wind_dir_deg` (replaced) | 359° and 1° currently sit at opposite ends. Low priority; wind direction is probably weak. |

**Transformations to skip for trees:** scaling/standardising, log transforms, binning continuous weather into threshold flags (e.g. `prcp > 10`), and one-hot encoding low-cardinality categoricals. All are monotone re-expressions a tree already handles, so expect Δ ≈ 0. Binning only adds noise to the threshold search.

### Code: transformations 1, 2 and 7

```python
import numpy as np
import pandas as pd

def hhmm_to_min(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.zfill(4)
    h = s.str[:2].astype(int)
    m = s.str[2:].astype(int)
    out = h * 60 + m
    return out.where(out < 1440, 1439)   # BTS uses '2400' for midnight -> clamp to 23:59

for df in (train, val, test):
    df["dep_min"] = hhmm_to_min(df["CRSDepTime"])
    df["arr_min"] = hhmm_to_min(df["CRSArrTime"])
    df["dep_hour"] = df["dep_min"] // 60
    df["arr_hour"] = df["arr_min"] // 60
    df.drop(columns=["CRSDepTime", "CRSArrTime"], inplace=True)   # replaced, not "selected away"

    df["dest_snow_unknown"] = df["dest_snow_unknown"].map(
        {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})        # object -> float, NaN preserved
    df["origin_snow_unknown"] = df["origin_snow_unknown"].astype(float)

# One shared categorical dtype per column, defined on TRAIN only.
cat_cols = [c for c in train.columns if str(train[c].dtype) == "category"]
for c in cat_cols:
    dtype = pd.CategoricalDtype(train[c].cat.categories)
    for df in (train, val, test):
        df[c] = df[c].astype(str).astype(dtype)   # unseen 2021 levels become NaN (explicit, not a wrong code)
```

Making unseen levels explicit NaN is the right choice here. Several operating carriers changed between 2019 and 2021 (e.g. ExpressJet stopped flying in 2020), and some 2021 tails and routes did not exist in training. Check how many val/test rows hit NaN this way: `test[c].isna().mean()` for each column.

---

## 2. Encoding the high-cardinality categoricals

| Column | Levels | Recommendation |
|---|---|---|
| `Origin` (18), airlines (11/16/26), `DestState` (52) | low | **Native categorical.** LightGBM's gradient-sorted category splits are well suited here. |
| `Dest` (276) | medium | Native categorical is acceptable. Default `min_data_per_group=100` and `cat_smooth=10` give some protection. Also add `dest_freq` (count) so rare destinations get grouped sensibly. |
| `Origin_Dest` route (~1–2k) | high | **Out-of-fold smoothed target encoding** plus route frequency. Do not use as native categorical. |
| `Tail_Number` (6380) | very high, non-stationary | **Replace** with `tail_freq`, `tail_carrier_share`, and the rotation features (Q3). Do not target-encode: a tail's 2018–19 delay rate says little about 2021, and most predictive value lies in its daily rotation, not its identity. |
| `Flight_Number_*` (7k, int64) | high | Keep numeric as is. Number ranges carry meaning (regional carriers use 3000–6000 and up; low numbers are trunk/flagship routes), and a numeric split exploits that cheaply. Optionally add an OOF target encoding of `(Operating_Airline, Flight_Number)`. Expect weak transfer, because airlines renumbered heavily after COVID schedule cuts. |

**Why not native categorical for the high-cardinality columns:** with fixed hyperparameters you cannot raise `cat_l2`/`min_data_per_group`. LightGBM's categorical split sorts levels by gradient/hessian *on the training rows*, so with thousands of levels it fits noise. The result is a high training gain, a deceptively early "best" iteration, and poor validation transfer.

**Target encoding without leakage:**
1. Compute statistics **on training rows only**.
2. For the training rows themselves, use **out-of-fold** values. Folds should be **time blocks** (e.g. by `Year*12+Month` grouped into 5 folds), not random rows. Random folds leak same-day correlated delays: a storm day's flights would encode each other.
3. Smooth toward the global mean: `te = (sum_y + m*prior) / (n + m)`, with `m` ≈ 50–200.
4. For val/test, use the statistics from **all** training rows. Unseen levels get the prior or NaN.
5. Never compute any encoding using val/test labels. Never re-fit encodings on 2021 data.

```python
from sklearn.model_selection import GroupKFold

def oof_target_encode(train, others, key, y="ArrDel15", m=100, n_folds=5):
    prior = train[y].mean()
    groups = train["Year"] * 12 + train["Month"]          # time blocks
    te_train = pd.Series(np.nan, index=train.index)
    for fit_idx, enc_idx in GroupKFold(n_folds).split(train, groups=groups):
        st = train.iloc[fit_idx].groupby(key, observed=True)[y].agg(["sum", "count"])
        enc = (st["sum"] + m * prior) / (st["count"] + m)
        te_train.iloc[enc_idx] = train.iloc[enc_idx][key].map(enc).astype(float).values
    st = train.groupby(key, observed=True)[y].agg(["sum", "count"])
    enc_full = (st["sum"] + m * prior) / (st["count"] + m)
    outs = [df[key].map(enc_full).astype(float).fillna(prior) for df in others]
    return te_train.fillna(prior), outs

for df in (train, val, test):
    df["route"] = df["Origin"].astype(str) + "_" + df["Dest"].astype(str)

train["route_te"], (val["route_te"], test["route_te"]) = oof_target_encode(train, [val, test], "route")
```

**Frequency encoding:** use training counts, *normalised* per period. 2021 traffic was lower, so raw counts shift. Express frequency as a share of the period's flights, or rank, rather than an absolute count:

```python
tail_share = train["Tail_Number"].value_counts(normalize=True)
for df in (train, val, test):
    df["tail_freq"] = df["Tail_Number"].map(tail_share).astype(float)   # NaN = unseen aircraft (informative)
```

---

## 3. Derived features (existing columns only)

**[L]** marks features that need statistics **learned from training data** and must be fit on 2018–19 only. Everything else is computed per row or per day from the *schedule*, which is known before departure, so it is legitimately computable on val/test as well.

### Calendar
```python
from pandas.tseries.holiday import USFederalHolidayCalendar

for df in (train, val, test):
    df["date"] = pd.to_datetime(dict(year=df.Year, month=df.Month, day=df.DayofMonth))
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

hol = USFederalHolidayCalendar().holidays("2017-12-01", "2022-01-31")
hol_arr = hol.values.astype("datetime64[D]")
def days_to_nearest_holiday(d):
    d = d.values.astype("datetime64[D]")
    diff = (hol_arr[None, :] - d[:, None]).astype(int)       # fine: ~1.7k unique dates
    signed = diff[np.arange(len(d)), np.abs(diff).argmin(1)]
    return signed

for df in (train, val, test):
    u = pd.Series(df["date"].unique())
    m = dict(zip(u, days_to_nearest_holiday(u)))
    df["days_to_holiday"] = df["date"].map(m)                 # signed: -3 = 3 days after
    df["is_holiday_window"] = df["days_to_holiday"].abs().le(3).astype(int)
```

- Use a signed distance. Travel peaks *before* Thanksgiving and *after* Christmas.
- `day_of_year` lets the tree isolate the late-December peak.
- Apply the same code to 2021. It contains no learned statistics.

### Schedule and congestion (computed per day from the schedule; no labels)
```python
for df in (train, val, test):
    g = df.groupby(["Origin", "date"], observed=True)
    df["orig_day_deps"] = g["dep_min"].transform("size")
    df["orig_hour_deps"] = df.groupby(["Origin", "date", "dep_hour"], observed=True)["dep_min"].transform("size")
    df["orig_hour_share"] = df["orig_hour_deps"] / df["orig_day_deps"]        # transfers across volume changes
    df["carrier_orig_day_deps"] = df.groupby(["Origin", "date", "Operating_Airline"],
                                             observed=True)["dep_min"].transform("size")
    df["dest_hour_arrs_from_scope"] = df.groupby(["Dest", "date", "arr_hour"],
                                                 observed=True)["dep_min"].transform("size")
```

- **Caveat:** these counts only see flights *departing from your 18 airports*. Destination arrival counts are therefore partial.
- If val/test were subsampled differently from train, absolute counts won't match. The shares are safer.
- **[L]** Optionally add `orig_day_deps / train median for that Origin & DayOfWeek` to express relative load. Use training medians only.

### Aircraft rotation (likely the strongest new signal)
```python
for df in (train, val, test):
    df.sort_values(["Tail_Number", "date", "dep_min"], inplace=True)
    g = df.groupby(["Tail_Number", "date"], observed=True)
    df["leg_of_day"] = g.cumcount() + 1                       # among legs visible in the data
    df["legs_today"] = g["dep_min"].transform("size")
    prev_dest = g["Dest"].shift(1)
    prev_arr = g["arr_min"].shift(1)
    chained = prev_dest.astype(str) == df["Origin"].astype(str)
    df["sched_turn_min"] = (df["dep_min"] - prev_arr).where(chained)   # both local at this airport -> no TZ issue
    df["first_dep_of_tail_day"] = g["dep_min"].transform("min")
```

Short scheduled turnarounds and late legs of the day propagate delays.

**I'm unsure here.** BTS `Tail_Number` is the aircraft *that actually flew*. Equipment swaps happen partly *because of* delays, so tail-based features carry slight post-hoc information. The assignment is mostly known the day before, but you should state this caveat in your report. Coverage is also partial: the previous leg is only visible if it departed from a scoped airport, so many `sched_turn_min` values will be NaN. LightGBM handles that natively.

### Route and time-zone
- `route` with OOF target encoding **[L]** and `route_freq` share **[L]** (see Q2).
- `sched_speed = Distance / CRSElapsedTime`. Padded schedules (low implied speed) absorb delays, which is a real airline-scheduling effect. This takes two levels of splits for a tree to approximate, so the explicit ratio helps.
- **[L]** `sched_padding = CRSElapsedTime − train median CRSElapsedTime for this route`. Airlines padded schedules more over time, so this partly captures that drift.

### Weather
```python
for df in (train, val, test):
    for p in ("origin", "dest"):
        df[f"{p}_frozen_precip"] = ((df[f"{p}_prcp_mm"] > 0) & (df[f"{p}_tmax_c"] <= 1)).astype(float)
        df.loc[df[f"{p}_prcp_mm"].isna(), f"{p}_frozen_precip"] = np.nan
        df[f"{p}_temp_range"] = df[f"{p}_tmax_c"] - df[f"{p}_tmin_c"]
        rad = np.deg2rad(df[f"{p}_wind_dir_deg"])
        df[f"{p}_wind_sin"], df[f"{p}_wind_cos"] = np.sin(rad), np.cos(rad)   # replaces *_wind_dir_deg
    df["max_prcp_od"] = df[["origin_prcp_mm", "dest_prcp_mm"]].max(axis=1)
    df["max_wind_od"] = df[["origin_wind_speed_kmh", "dest_wind_speed_kmh"]].max(axis=1)
    df["summer_rain"] = df["origin_prcp_mm"] * (df["origin_tmax_c"] >= 25)   # convective proxy, matters for Jul–Dec test
```

- **[L]** Climatology anomalies: `origin_tavg_anom = origin_tavg_c − train mean(tavg | Origin, Month)`. Do the same for pressure. A pressure drop relative to normal flags storms. Fit on training rows only and map onto val/test.
- **[L]** Airport-relative extremity: `origin_prcp_pctl` = the training percentile of today's precipitation for this airport. 10 mm in Phoenix and 10 mm in Atlanta mean different things.
- Plain thresholds (`prcp > 5`) are not worth adding; the tree finds them.

---

## 4. Time representation, midnight and time zones

- **Use minutes since midnight (numeric) plus hour.** Cyclic sin/cos encoding is unnecessary for trees and can hurt: the 23:00/01:00 wrap-around matters little for delays, and a raw ordinal lets one split express "late day". Keep `DepTimeBlk`/`ArrTimeBlk` for now; feature selection can remove them as redundant.
- **`'2400'`:** BTS occasionally uses it. Map it to 1439 (as above) or to 0 on the next day. Either way, make sure `int('2400')` doesn't become 1440 minutes.
- **All CRS times are local.** Derive the time-zone difference and an overnight flag from existing columns:

```python
for df in (train, val, test):
    raw = (df["arr_min"] - df["dep_min"] - df["CRSElapsedTime"]) % 1440
    df["tz_diff_h"] = ((raw + 720) % 1440 - 720) / 60.0
    df["tz_diff_h"] = df["tz_diff_h"].round()                     # -3..+3 normally (HI/AK: larger)
    df["overnight"] = (df["dep_min"] + df["CRSElapsedTime"] + df["tz_diff_h"] * 60 >= 1440).astype(int)
    df["arr_min_origin_clock"] = df["dep_min"] + df["CRSElapsedTime"]   # monotone "how late in the origin's day"
```

  - `tz_diff_h` separates eastbound flights (losing hours, often red-eyes) from westbound ones.
  - Red-eyes and overnight flights have a distinctive delay profile, often lower.
  - Sanity check: the rounding residual should almost always be 0. Rows where it isn't may be schedule errors or DST-boundary days.

---

## 5. What hides information, or won't transfer to 2021

**Hides information**
1. `CRSDepTime`/`CRSArrTime` as unordered categoricals. This is the biggest representational problem; fixed in transformation 2.
2. `Tail_Number` identity versus rotation. The useful part (position in the day's rotation) isn't expressible per row; the harmful part (identity) is.
3. There is no actual date. Holidays are invisible.
4. Absolute weather instead of weather relative to the airport's climate.
5. `dest_snow_unknown` is `object` dtype, so it is probably silently mishandled.
6. Numerous duplicate IDs (`OriginAirportID`, `OriginAirportSeqID`, `OriginWac`, `DOT_ID_*`, `IATA_Code_*`). They don't hide information, but they dilute feature sampling (`feature_fraction`) and split importance. Leave them for the selection stage; I'd expect removing them there to be roughly neutral or slightly positive.

**Won't transfer to 2021**
1. **`Year`** only takes 2018 and 2019. Every 2021 row falls into the `Year ≥ 2019` branch, so the model applies 2019-specific adjustments to 2021. That is noise at best. Flag it as a strong candidate for removal in feature selection. I'd guess removal is neutral to slightly positive (+0.000 to +0.004).
2. **`Tail_Number`, flight numbers, and `DestAirportSeqID`** (SeqIDs change over time). Fleets were retired in 2020 and networks were reshaped.
3. **Absolute congestion counts.** 2021 schedules were thinner in H1 and recovered in H2. Prefer shares and ratios.
4. **Carrier and codeshare structure.** Regional operators changed (e.g. ExpressJet ceased operations, some contracts moved), so some `Operating_Airline` values in 2021 are new or very differently sized.
5. **Target-encoded statistics** reflect the 2018–19 regime. They are still the best available; just apply heavy smoothing.
6. **The 2021 recovery had its own delay causes** (staffing shortages in summer and autumn 2021). No pre-departure feature in this table captures them. This is a ceiling on what transformations can achieve.

---

## 6. Predicted effect on test F1 (relative to 0.3567)

These are rough guesses with wide uncertainty, so treat them as hypotheses to test. They assume a noise floor around ±0.002–0.003.

| Transformation | Direction | Rough Δ test F1 | Confidence |
|---|---|---|---|
| 1. Shared categorical dtypes, object → numeric | 0 if already aligned; **large +** if codes were misaligned | 0 to +0.02 | high that it's correct, unknown size |
| 2. HHMM → minutes (replacing categoricals) | ↑ | +0.002 to +0.008 (small because `DepTimeBlk` already carries the hour) | medium |
| 3. `Tail_Number` → frequency (removing the native 6k-level categorical) | ↑ | +0.002 to +0.010 | medium |
| 4. Rotation features (leg of day, turnaround) | ↑ | +0.003 to +0.015 | low–medium (partial coverage, tail-swap caveat) |
| 5. Congestion shares/counts | ↑ | +0.001 to +0.006 | medium |
| 6. Holidays / day of year | ↑ slightly | +0.000 to +0.004 (the test period contains July 4, Thanksgiving and Christmas) | medium |
| 7. Overnight / time-zone difference | ≈ | +0.000 to +0.002 | medium |
| 8. Route OOF target encoding plus frequency | ↑ slightly | +0.000 to +0.004 (Origin and Dest separately already cover much of it) | medium |
| 8b. Flight-number target encoding | ≈ or ↓ | −0.003 to +0.002 (renumbering after COVID) | low |
| 9. Weather interactions and anomalies | ↑ slightly | +0.000 to +0.004 | low |
| 10. Wind-direction sin/cos | ≈ | ±0.001 | medium |
| Scaling, log transforms, threshold bins, one-hot | ≈ | ±0.001 (noise) | high |
| (Selection stage) dropping `Year` | ≈ / ↑ | +0.000 to +0.004 | low–medium |

Combined, a realistic outcome is roughly **0.36–0.38**. The gains are not additive: rotation, congestion and time features overlap.

**Suggested experiment order:**
1. Transformation 1 (correctness)
2. Transformation 2
3. Transformation 3
4. Transformation 4
5. Transformation 5
6. Transformations 6 and 7 together
7. Transformation 8
8. Transformation 9

Log the validation F1, test F1, best iteration and chosen threshold for every run. The best-iteration count is a good overfitting diagnostic: if it drops sharply after adding a high-cardinality feature, that feature is being memorised.

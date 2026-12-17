Another AI assistant was given the question below and produced the answer that follows it. Act as a critical reviewer.

1. Which of its recommendations are correct and important?
2. Which are wrong, risky or unsupported by the data shown in the question? Explain why, citing the data where possible.
3. What important points did it miss?
4. If you had to merge its answer with your own best judgment, what would the final recommendation be (short list)?

Answer from your own knowledge and the material below only. Answer in Markdown.

=== QUESTION GIVEN TO THE OTHER ASSISTANT ===

I am a university student building a data science pipeline for a course project. Integration, cleaning and transformation are done. I need your help with the **feature selection** stage.

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)? Inputs may only use information known before departure: schedule, airline, route, and the day's weather at the origin airport and (when available) the destination airport.

**How every change is measured.**
- Time split: train on 2018-2019, validation = Jan-Jun 2021, test = Jul-Dec 2021. The validation and test flights and their labels are fixed for every experiment. 2020 (COVID-19) is not used for training.
- Model: LightGBM, fixed hyperparameters (255 leaves, min 1000 rows per leaf, learning rate 0.08, feature/bagging fraction 0.8), native handling of missing values and of categorical columns, early stopping on validation, threshold chosen on validation to maximise F1.
- Main metric: F1 of the "delayed" class on the test set. Decisions must be made on validation, not on test.

**Measured so far.**

| Stage | Features | Validation F1 | Test F1 |
|---|---|---|---|
| Baseline (raw) | 72 | 0.3328 | 0.3539 |
| After cleaning | 60 | 0.3317 | 0.3567 |
| After the core transformations (times parsed, cyclic hour/month, weekend, temperature range) | 69 | 0.3360 | 0.3618 |
| A hand-picked 30-feature list (airline, airports, calendar, hour, distance, duration, origin/destination weather) | 30 | 0.3354 | 0.3601 |

The full candidate list (82 columns after all proposed transformations; types, cardinality, nulls) is in the data context below.

**Functional dependencies found earlier in this project (exact in the data):**
- `Origin` determines `OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, `OriginCityName`, `OriginState`, `OriginStateFips`, `OriginStateName`, `OriginWac`; the same holds for `Dest`.
- `Marketing_Airline_Network` = `IATA_Code_Marketing_Airline` and determines `DOT_ID_Marketing_Airline`; the same holds for the operating airline.
- `Month` determines `Quarter`; `CRSDepTime` determines `DepTimeBlk`; `CRSArrTime` determines `ArrTimeBlk`; `Distance` determines `DistanceGroup`.
- `Year` takes only the values 2018 and 2019 in training, and only 2021 in validation and test.

**Please answer:**
1. Which feature-selection method(s) would you use here, and why? Consider filter, embedded and wrapper methods, the cost of retraining (each fit takes about 3 minutes), and the risk of overfitting the selection to the validation set.
2. Go through the candidate columns: which would you drop, and why (redundant by an FD, does not transfer to 2021, too high cardinality, leakage risk, near-constant, ...)? Which must be kept?
3. Propose a concrete final feature list. If you propose alternatives, rank them in the order you would test them.
4. How should the selection be validated so that the test set stays untouched, and how would you check that the selected features are stable over time (2018-2019 vs 2021)?
5. Predict the test F1 of your proposed list compared with the 69-feature and 30-feature results above.

Answer in Markdown, with pandas/LightGBM snippets where they help. Be concrete and say when you are unsure.

---

# Data context for the feature-selection stage

Produced by `scripts/prompt_context.py`-style profiling of the **cleaned and transformed** modelling table (training rows 2018-2019, 3545263 rows). `origin_*` = weather at the departure airport, `dest_*` = at the destination (NaN when the destination is not one of the 18 scoped airports, 81.3% of training rows).

Delay rate in training: 18.2%; validation (Jan-Jun 2021): 13.6%; test (Jul-Dec 2021): 19.4%.

## Candidate columns after cleaning and transformation (82)

| column | dtype | distinct_in_train | null_pct | examples |
|---|---|---|---|---|
| year | int64 | 2 | 0.0 | 2018, 2019 |
| Quarter | int64 | 4 | 0.0 | 1, 2, 3, 4 |
| month | int64 | 12 | 0.0 | 1, 2, 3, 4 |
| day_of_month | int64 | 31 | 0.0 | 1, 2, 3, 4 |
| day_of_week | int64 | 7 | 0.0 | 1, 2, 3, 4 |
| airline_code | category | 11 | 0.0 | AA, AS, B6, DL |
| Operated_or_Branded_Code_Share_Partners | category | 16 | 0.0 | AA, AA_CODESHARE, AS, B6 |
| DOT_ID_Marketing_Airline | category | 11 | 0.0 | 19805, 19930, 20409, 19790 |
| IATA_Code_Marketing_Airline | category | 11 | 0.0 | AA, AS, B6, DL |
| Flight_Number_Marketing_Airline | int64 | 7031 | 0.0 | 139, 495, 607, 610 |
| Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| DOT_ID_Operating_Airline | category | 26 | 0.0 | 19805, 20304, 20452, 20397 |
| IATA_Code_Operating_Airline | category | 26 | 0.0 | AA, OO, YX, OH |
| Tail_Number | category | 6380 | 0.0 | N9015D, N814AW, N604AW, N679AW |
| Flight_Number_Operating_Airline | int64 | 7044 | 0.0 | 139, 495, 607, 610 |
| OriginAirportID | category | 18 | 0.0 | 10397, 10423, 10466, 10529 |
| OriginAirportSeqID | category | 18 | 0.0 | 1039707, 1042302, 1046602, 1052906 |
| OriginCityMarketID | category | 15 | 0.0 | 30397, 30423, 30466, 30529 |
| origin_airport | category | 18 | 0.0 | ATL, AUS, AZA, BDL |
| OriginCityName | category | 15 | 0.0 | Atlanta, GA, Austin, TX, Phoenix, AZ, Hartford, CT |
| OriginState | category | 14 | 0.0 | GA, TX, AZ, CT |
| OriginStateFips | category | 14 | 0.0 | 13, 48, 04, 09 |
| OriginStateName | category | 14 | 0.0 | Georgia, Texas, Arizona, Connecticut |
| OriginWac | category | 14 | 0.0 | 34, 74, 81, 11 |
| DestAirportID | category | 276 | 0.0 | 13303, 14107, 11298, 11057 |
| DestAirportSeqID | category | 302 | 0.0 | 1330303, 1410702, 1129806, 1105703 |
| DestCityMarketID | category | 251 | 0.0 | 32467, 30466, 30194, 31057 |
| dest_airport | category | 276 | 0.0 | MIA, PHX, DFW, CLT |
| DestCityName | category | 268 | 0.0 | Miami, FL, Phoenix, AZ, Dallas/Fort Worth, TX, Charlotte, NC |
| DestState | category | 52 | 0.0 | FL, AZ, TX, NC |
| DestStateFips | category | 52 | 0.0 | 12, 04, 48, 37 |
| DestStateName | category | 52 | 0.0 | Florida, Arizona, Texas, North Carolina |
| DestWac | category | 52 | 0.0 | 33, 81, 74, 36 |
| DepTimeBlk | category | 19 | 0.0 | 0700-0759, 1100-1159, 1700-1759, 1500-1559 |
| ArrTimeBlk | category | 19 | 0.0 | 0900-0959, 1300-1359, 1900-1959, 1700-1759 |
| crs_elapsed_min | float64 | 557 | 0.0 | 117.0, 257.0, 155.0, 156.0 |
| distance_mi | float64 | 870 | 0.0 | 594.0, 1587.0, 731.0, 226.0 |
| DistanceGroup | int64 | 11 | 0.0 | 3, 7, 1, 8 |
| origin_tmax_c | float64 | 113 | 0.0 | -1.6, 0.0, 22.8, -11.0 |
| origin_tmin_c | float64 | 107 | 0.0 | -7.7, -4.3, 6.1, -20.5 |
| origin_tavg_c | float64 | 626 | 0.0 | -4.1, -2.3, 13.4, -15.7 |
| origin_prcp_mm | float64 | 240 | 0.0 | 0.0, 1.0, 5.3, 17.3 |
| origin_snow_depth_mm | float64 | 21 | 0.0 | 0.0, 80.0, 50.0, 30.0 |
| origin_wind_speed_kmh | float64 | 212 | 0.0 | 21.2, 12.2, 5.4, 11.5 |
| origin_wind_dir_deg | float64 | 360 | 17.87 | 330.0, 309.0, 353.0, 294.0 |
| origin_pressure_hpa | float64 | 425 | 0.0 | 1031.5, 1040.1, 1019.3, 1026.1 |
| origin_season | category | 4 | 0.0 | Winter, Spring, Summer, Autumn |
| origin_snow_unknown | int8 | 2 | 0.0 | 0, 1 |
| dest_tmax_c | float64 | 113 | 81.33 | 22.8, -3.2, -10.5, 6.7 |
| dest_tmin_c | float64 | 107 | 81.33 | 6.1, -10.5, -17.7, -4.9 |
| dest_tavg_c | float64 | 626 | 81.33 | 13.4, -7.4, -14.7, -0.4 |
| dest_prcp_mm | float64 | 240 | 81.33 | 0.0, 1.0, 5.3, 2.5 |
| dest_snow_depth_mm | float64 | 21 | 81.33 | 0.0, 50.0, 80.0, 30.0 |
| dest_wind_speed_kmh | float64 | 212 | 81.33 | 5.4, 18.7, 26.3, 5.0 |
| dest_wind_dir_deg | float64 | 360 | 84.87 | 318.0, 294.0, 309.0, 285.0 |
| dest_pressure_hpa | float64 | 425 | 81.33 | 1019.3, 1032.4, 1023.6, 1028.6 |
| dest_season | category | 4 | 81.33 | Winter, Spring, Summer, Autumn |
| dest_snow_unknown | object | 2 | 81.33 | False, True |
| origin_day_departures | int64 | 1037 | 0.0 | 810, 157, 16, 83 |
| origin_hour_departures | int64 | 106 | 0.0 | 13, 44, 49, 73 |
| dest_day_arrivals_from_scope | int64 | 216 | 0.0 | 59, 87, 124, 106 |
| crs_dep_min | int64 | 1252 | 0.0 | 455, 697, 1050, 959 |
| crs_arr_min | int64 | 1400 | 0.0 | 572, 834, 1145, 1055 |
| route | category | 1241 | 0.0 | ATL-MIA, ATL-PHX, ATL-DFW, ATL-CLT |
| days_to_holiday | int64 | 98 | 0.0 | 0, -1, -2, -3 |
| day_of_year | int32 | 365 | 0.0 | 1, 2, 3, 4 |
| origin_freezing_precip | int8 | 2 | 0.0 | 0, 1 |
| dest_freezing_precip | int8 | 2 | 0.0 | 0, 1 |
| max_prcp_mm | float64 | 240 | 0.0 | 0.0, 1.0, 5.3, 2.5 |
| max_snow_depth_mm | float64 | 21 | 0.0 | 0.0, 50.0, 80.0, 30.0 |
| origin_tmax_anomaly_c | float64 | 5584 | 0.0 | -13.107796705199453, -16.44746901911363, 1.6306214689265524, -12.546645299145299 |
| crs_dep_hour | int64 | 24 | 0.0 | 7, 11, 17, 15 |
| crs_dep_minute | int64 | 60 | 0.0 | 35, 37, 30, 59 |
| crs_arr_hour | int64 | 24 | 0.0 | 9, 13, 19, 17 |
| crs_arr_minute | int64 | 60 | 0.0 | 32, 54, 5, 35 |
| dep_hour_sin | float64 | 21 | 0.0 | 0.9659258262890683, 0.258819045102521, -0.9659258262890683, -0.7071067811865471 |
| dep_hour_cos | float64 | 22 | 0.0 | -0.25881904510252063, -0.9659258262890682, -0.7071067811865479, 0.2588190451025203 |
| month_sin | float64 | 11 | 0.0 | 0.0, 0.49999999999999994, 0.8660254037844386, 1.0 |
| month_cos | float64 | 11 | 0.0 | 1.0, 0.8660254037844387, 0.5000000000000001, 6.123233995736766e-17 |
| is_weekend | int8 | 2 | 0.0 | 0, 1 |
| origin_temp_range_c | float64 | 346 | 0.0 | 6.1, 4.3, 16.700000000000003, 9.5 |
| dest_in_scope | int8 | 2 | 0.0 | 0, 1 |

=== THE OTHER ASSISTANT'S ANSWER ===

# Feature selection for the `ArrDel15` LightGBM pipeline

## TL;DR

- **Method:** Use three stages, cheapest first. (1) Rule-based filtering: drop columns that are FD-redundant, ID-like, leaky or that don't transfer to 2021. (2) One embedded/permutation pass plus adversarial validation. (3) A small **grouped** backward-elimination wrapper of about 10 groups. Judge each wrapper step on a threshold-free metric, on both an inner 2018→2019 split and the 2021 validation set.
- **Final list:** About 31 features (list A below).
- **Expected result:** A test F1 of about **0.362 ± 0.004**, statistically the same as the 69-feature model. The real benefit is a smaller, safer model that relies less on 2018-19 quirks. Feature selection with gradient-boosted trees on 3.5M rows rarely gains more than a few thousandths of F1. The validation/test base-rate gap (13.6% vs 19.4%) moves F1 more than any feature choice.

---

## 1. Which selection methods, and why

| Family | Use it? | Role here |
|---|---|---|
| **Filter (rules)** | Yes, first | Free. FDs, constants, ID-like columns, high cardinality, things that don't exist in 2021 (`year`). Most of the 82 → ~31 reduction happens here, with **no model fits** and so **no validation overfitting**. |
| **Filter (shift)**: adversarial validation, PSI | Yes | The main risk is temporal transfer (2018-19 → 2021), not irrelevance. A classifier separating train rows from 2021 rows shows which features encode "which year is this". |
| **Embedded** (LightGBM gain / SHAP) | Yes, for diagnostics only | One fit. Gain importance is biased toward high-cardinality and continuous features (`Tail_Number`, `crs_dep_min`, `route`), so don't rank-and-cut on it. |
| **Permutation importance on validation** | Yes | Needs **no retraining**, only re-prediction. Do it by **group**: permuting `origin_tmax_c` alone looks useless because `origin_tavg_c` covers for it. |
| **Wrapper** | Only grouped and small | Full RFE over 82 features is about 3,000 fits (about 150 h) and would overfit validation. Grouped backward elimination over about 10 groups is about 10 fits per round (about 30 min), or about 8 min on a 20% training subsample for ranking. |

**Guarding against validation overfitting:**
- Make decisions on **PR-AUC / log-loss**, not threshold-tuned F1. F1 with a re-optimised threshold is noisy and partly measures threshold luck. Report F1, but don't select on it.
- Accept a change only if it **doesn't hurt on both** the inner split (train 2018 → evaluate 2019) and the 2021 validation set.
- Use a **date-block bootstrap** for confidence intervals. Delays are strongly correlated within a day (storms), so a flight-level bootstrap understates the noise. As a guess, the validation F1 SE is roughly 0.002–0.004. Your 69 vs 30 difference on validation (0.0006) is therefore noise.
- Limit yourself to a fixed budget of about 5 candidate lists, and freeze the choice before touching test.

---

## 2. Column-by-column decisions

### Drop: functional dependencies or exact redundancy (trees gain nothing)
| Drop | Because | Keep instead |
|---|---|---|
| `Quarter` | FD of month | `month` |
| `DepTimeBlk`, `ArrTimeBlk` | FD of CRS times | `crs_dep_min`, `crs_arr_min` |
| `DistanceGroup` | FD of distance | `distance_mi` |
| `DOT_ID_Marketing_Airline`, `IATA_Code_Marketing_Airline` | = `airline_code` | `airline_code` |
| `DOT_ID_Operating_Airline`, `IATA_Code_Operating_Airline` | = `Operating_Airline` | `Operating_Airline` |
| `OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, `OriginCityName`, `OriginState*`, `OriginWac` | FD of origin | `origin_airport` |
| `DestAirportID`, `DestCityMarketID`, `DestCityName`, `DestState*`, `DestWac` | FD of dest | `dest_airport` |
| `DestAirportSeqID` | 302 > 276 distinct values: Seq IDs are *versioned* and change over time, so they also transfer badly | `dest_airport` |
| `crs_dep_hour`, `crs_dep_minute`, `crs_arr_hour`, `crs_arr_minute` | Derivable from the `*_min` columns; `minute` is noise | `crs_dep_min`, `crs_arr_min` |
| `dep_hour_sin/cos`, `month_sin/cos` | Cyclic encodings help linear models, not trees, and the wrap-around at midnight/December is irrelevant here | raw values |
| `is_weekend` | FD of `day_of_week` (harmless, but adds nothing) | `day_of_week` |
| `origin_temp_range_c` | = tmax − tmin | the two raw values |
| `origin_season`, `dest_season` | (Almost) FD of month and date. Check whether the definition is month-based. | `month` |
| `day_of_year` | ≈ FD of (month, day_of_month); none of the years are leap years | `month` |
| `dest_in_scope` | = `dest_tmax_c.notna()`, which a function of `dest_airport` | LightGBM's NaN handling |
| `Operated_or_Branded_Code_Share_Partners` | Most likely ≈ f(marketing, operating) airline; verify with an FD check | the two airline columns |

### Drop: doesn't transfer to 2021
- **`year`**: This is the clearest case. 2021 never appears in training. A split at 2018.5 sends every 2021 row down the "2019" branch, so the model silently treats 2021 as 2019. It's a trend proxy that can't generalise.
- **`day_of_month` and `day_of_year`**: with ~4,850 training flights per calendar day and `min_data_in_leaf=1000`, a leaf can isolate **individual dates**. The model then memorises 2018/2019 storms ("Jan 4 is bad", the 2018 bomb cyclone), which won't recur on the same dates in 2021. `days_to_holiday` + `day_of_week` + `month` keep the genuine calendar signal. I'll test `day_of_month` back in as an alternative.

### Drop: high cardinality or ID-like
- **`Flight_Number_Marketing_Airline`, `Flight_Number_Operating_Airline`**: about 7,000 arbitrary IDs treated as integers. Numbering gets reassigned between schedule seasons and years. The faint signal they carry (regional vs mainline number ranges) is already in `Operating_Airline`.
- **`Tail_Number`** (6,380 values): fleet churn between 2019 and 2021 means many aircraft will be unseen. **There is also a leakage risk:** the tail assignment is finalised close to departure, and aircraft swaps happen *because of* disruptions. The rule "only information known before departure" is borderline at best.
- **`route`** (1,241 values): this is origin×dest, which trees can learn from the two columns. A high-cardinality categorical feature with 255 leaves tends to overfit route-level delay rates from 2018-19. I'll test it as variant C.

### Drop or fix: data artifacts
- **`origin_wind_dir_deg`, `dest_wind_dir_deg`**: circular (359° ≈ 1°), 18% null, and weak on their own. Drop them. If you want to keep them, encode as sin/cos times wind speed. A runway-crosswind feature would be the "right" version, but that's out of scope.
- **`origin_snow_unknown`, `dest_snow_unknown`**: these describe station reporting, not weather. Their rate can change between years when station coverage changes. Check their 2021 rate. If it shifts, drop the flags and set `snow_depth = NaN` when unknown, so LightGBM handles it natively. ⚠️ `dest_snow_unknown` is **`object`** dtype: LightGBM will reject it or mishandle it. Cast it or drop it.

### Keep but verify for leakage (important)
- **`origin_day_departures`, `origin_hour_departures`, `dest_day_arrivals_from_scope`**: scheduled congestion is legitimate pre-departure information **only if it is counted on the full schedule including cancelled and diverted flights**. If cleaning removed cancellations before counting, a low count means "many cancellations today", i.e. a bad-weather day, which is future information leaking in. These counts also shift: H1 2021 traffic was still depressed. Check both before trusting them; variant B drops them.
- **`origin_tmax_anomaly_c`**: keep it only if the climatology (the mean by airport and day of year) was computed **on 2018-19 training data only**. If it was computed using rows that include 2021, that's leakage of validation/test statistics. With only 2 years of training data, the "climatology" is also noisy. Note that 5,584 distinct values means it's very fine-grained.
- **Daily weather aggregates in general**: daily `prcp` / `tmax` include hours *after* departure, so they amount to a perfect forecast. Your task definition allows "the day's weather", so this is fine, but state it as an assumption in the report.

### Fix: an inconsistency spotted in the profile
`dest_freezing_precip` has **0% nulls**, yet destination weather is missing for 81% of rows. So "unknown" is being encoded as 0 ("no freezing precipitation"). Set it to NaN when `dest_in_scope == 0`:
```python
df.loc[df["dest_in_scope"] == 0, "dest_freezing_precip"] = np.nan
```

### Must keep
Airline (marketing and operating), origin, dest, scheduled departure/arrival time, distance, elapsed time, month, day of week, holiday proximity, and origin weather (prcp, snow, wind, temperature, pressure). These carry the known delay drivers and transfer across years.

---

## 3. Proposed feature lists (in testing order)

### List A: recommended (31 features)
```python
LIST_A = [
    # calendar (3)
    "month", "day_of_week", "days_to_holiday",
    # schedule (4)
    "crs_dep_min", "crs_arr_min", "crs_elapsed_min", "distance_mi",
    # carrier (2)
    "airline_code", "Operating_Airline",
    # airports (2)
    "origin_airport", "dest_airport",
    # congestion (3): only if counted incl. cancellations
    "origin_day_departures", "origin_hour_departures", "dest_day_arrivals_from_scope",
    # origin weather (8)
    "origin_tmax_c", "origin_tmin_c", "origin_prcp_mm", "origin_snow_depth_mm",
    "origin_wind_speed_kmh", "origin_pressure_hpa", "origin_freezing_precip",
    "origin_tmax_anomaly_c",          # only if climatology is train-only
    # dest weather (7), NaN when out of scope
    "dest_tmax_c", "dest_tmin_c", "dest_prcp_mm", "dest_snow_depth_mm",
    "dest_wind_speed_kmh", "dest_pressure_hpa", "dest_freezing_precip",
    # combined (2)
    "max_prcp_mm", "max_snow_depth_mm",
]
```

### Alternatives (each a single change from A)
| Rank | Variant | Question it answers |
|---|---|---|
| 1 | **A** | the baseline |
| 2 | **B** = A − congestion counts | Do the counts transfer to the low-traffic H1 2021? (Most likely to differ; adversarial validation will tell you.) |
| 3 | **C** = A + `route` | Does route identity add anything beyond origin × dest? |
| 4 | **D** = A + `day_of_month` | Is there real intra-month signal, or only date memorisation? Expect inner-split gain but 2021 loss. |
| 5 | **E** = A + `origin_tavg_c`, `dest_tavg_c`, `Operated_or_Branded_Code_Share_Partners` | Are the "harmless extras" really harmless? |

Pick the variant with the best validation PR-AUC that is not worse on the inner split. Break ties in favour of the smaller list.

---

## 4. Validating without touching test, and checking stability

### 4a. Selection protocol
```python
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

PARAMS = dict(objective="binary", num_leaves=255, min_data_in_leaf=1000,
              learning_rate=0.08, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, verbose=-1)

def align_categories(train, *others, cols):
    # Critical: identical category codes across splits, otherwise LightGBM
    # categorical splits silently map to the wrong values.
    for c in cols:
        cats = train[c].astype("category").cat.categories
        train[c] = pd.Categorical(train[c], categories=cats)
        for o in others:
            o[c] = pd.Categorical(o[c], categories=cats)   # unseen -> NaN

def fit_eval(feats, tr, ev, seed=0, frac=1.0):
    tr_ = tr.sample(frac=frac, random_state=seed) if frac < 1 else tr
    dtr = lgb.Dataset(tr_[feats], tr_["ArrDel15"])
    dev = lgb.Dataset(ev[feats], ev["ArrDel15"], reference=dtr)
    m = lgb.train({**PARAMS, "seed": seed}, dtr, 5000, valid_sets=[dev],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(ev[feats], num_iteration=m.best_iteration)
    prec, rec, thr = precision_recall_curve(ev["ArrDel15"], p)
    f1 = (2 * prec * rec / (prec + rec + 1e-12))[:-1]
    return dict(pr_auc=average_precision_score(ev["ArrDel15"], p),
                f1=f1.max(), thr=thr[f1.argmax()], model=m, p=p)

# Inner temporal split: never sees 2021
inner_tr = train[train.year == 2018]
inner_ev = train[train.year == 2019]
```
Note: for the inner split, early stopping on `inner_ev` and scoring on it are slightly optimistic. This is fine for *comparing* lists, since the bias is the same for every list.

### 4b. Paired date-block bootstrap (is A really better than the 69-feature list?)
```python
def paired_block_bootstrap(y, p1, t1, p2, t2, dates, n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"y": y, "a": p1 >= t1, "b": p2 >= t2, "d": dates})
    groups = [g for _, g in df.groupby("d")]
    diffs = []
    for _ in range(n):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(f1_score(s.y, s.a) - f1_score(s.y, s.b))
    return np.percentile(diffs, [2.5, 50, 97.5])
```
If the interval contains 0, the lists are tied, so prefer the smaller one.

### 4c. Stability over time (2018-19 vs 2021)

**(i) Adversarial validation.** Which features reveal the period?
```python
adv = pd.concat([train[LIST_A].assign(is21=0).sample(500_000, random_state=0),
                 val[LIST_A].assign(is21=1)])
d = lgb.Dataset(adv[LIST_A], adv["is21"])
cv = lgb.cv({**PARAMS, "num_leaves": 63}, d, 300, nfold=3, stratified=True,
            metrics="auc", return_cvbooster=True)
imp = pd.Series(np.mean([b.feature_importance("gain") for b in cv["cvbooster"].boosters], 0),
                index=LIST_A).sort_values(ascending=False)
print(cv["valid auc-mean"][-1]); print(imp.head(10))
```
Expect a high AUC overall (traffic volumes, fleet and schedule changes). What matters is **which** features dominate. If `origin_day_departures` or `Operating_Airline` top the list, test variant B and/or merge the 2021-only regional carriers. Repeat with `year`, `day_of_year`, `Tail_Number` and the flight numbers included, to confirm they're the worst offenders. That gives you evidence for the report.

**(ii) PSI per numeric feature, plus category coverage:**
```python
def psi(a, b, bins=10):
    q = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1)))
    pa = np.histogram(a, q)[0] / len(a) + 1e-6
    pb = np.histogram(np.clip(b, q[0], q[-1]), q)[0] / len(b) + 1e-6
    return np.sum((pa - pb) * np.log(pa / pb))

for c in num_cols: print(c, round(psi(train[c].dropna(), val[c].dropna()), 3))
for c in cat_cols:
    unseen = ~val[c].isin(train[c].unique())
    print(c, f"{unseen.mean():.2%} of val rows have unseen categories")
```
As a rule of thumb, PSI above 0.25 means a large shift. Weather should be stable season-for-season. Congestion counts probably won't be.

**(iii) Importance stability.** Grouped permutation importance on the inner split (2019) and on validation (2021), then compare rankings:
```python
GROUPS = {"calendar": ["month","day_of_week","days_to_holiday"],
          "schedule": ["crs_dep_min","crs_arr_min"],
          "length": ["crs_elapsed_min","distance_mi"],
          "carrier": ["airline_code","Operating_Airline"],
          "airports": ["origin_airport","dest_airport"],
          "congestion": ["origin_day_departures","origin_hour_departures","dest_day_arrivals_from_scope"],
          "origin_wx": [c for c in LIST_A if c.startswith("origin_") and c not in ("origin_airport","origin_day_departures","origin_hour_departures")],
          "dest_wx": [c for c in LIST_A if c.startswith("dest_") and c not in ("dest_airport","dest_day_arrivals_from_scope")],
          "max_wx": ["max_prcp_mm","max_snow_depth_mm"]}

def group_perm_importance(model, X, y, groups, seed=0):
    base = average_precision_score(y, model.predict(X))
    rng, out = np.random.default_rng(seed), {}
    for g, cols in groups.items():
        Xp = X.copy(); idx = rng.permutation(len(X))
        for c in cols: Xp[c] = X[c].values[idx]   # permute jointly
        out[g] = base - average_precision_score(y, model.predict(Xp))
    return pd.Series(out).sort_values(ascending=False)
```
A group that ranks high in 2019 but drops a lot in 2021 is learning something period-specific. Spearman correlation of the two rankings above about 0.8 means stable. Also compare the delay rate per bin (by period) for the top features, i.e. whether "heavy rain → +X pp delay" holds in both periods.

**(iv) The wrapper itself.** Grouped backward elimination over `GROUPS`: about 9 fits per round, scored on both inner and validation PR-AUC, using 2–3 seeds or 20% subsamples to keep it under an hour. Remove a group only if removing it doesn't hurt on either split.

---

## 5. Predicted test F1

| List | Validation F1 | Test F1 |
|---|---|---|
| 69 features (measured) | 0.3360 | 0.3618 |
| 30 hand-picked (measured) | 0.3354 | 0.3601 |
| **List A (predicted)** | ~0.335–0.338 | **~0.362 (range 0.358–0.366)** |

**Reasoning:**
- A keeps every substantive signal group from the 69-feature list. It adds back the congestion counts and destination weather that the 30-feature list lacked. It drops `year` / `day_of_year` / IDs, which helps a little *if* they were in the 69 list. So I expect A ≥ the 30-feature list and about equal to the 69-feature list.
- **I'm not confident in the sign of A vs 69.** The difference will probably be inside the bootstrap interval (±0.003–0.005 with date clustering). If the congestion counts turn out to be leaky (counted after removing cancellations), A will look better on validation for the wrong reason. Fixing them might *lower* the score, and that would be the correct result.
- **The bigger lever is not features.** The F1-optimal threshold is chosen at a 13.6% base rate (validation) and applied at 19.4% (test). That mismatch probably costs more F1 than any feature change. Keep it out of this stage, but mention it in the report so that test-F1 differences between lists aren't over-interpreted.

**Before running anything, check:**
1. Were the congestion counts computed before or after dropping cancelled flights?
2. Is the anomaly climatology computed on 2018-19 only?
3. Which of `year`, `day_of_year`, `Tail_Number` and the flight numbers were in the 69-feature set?

The answers to these change the prediction more than anything else.

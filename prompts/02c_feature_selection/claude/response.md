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

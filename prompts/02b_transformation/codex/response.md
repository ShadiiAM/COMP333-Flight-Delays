The strongest first changes are **parsing scheduled times into numeric minutes, treating identifier numbers as categoricals, and adding a directed route category**. After those, test a small set of schedule and weather features. LightGBM already handles nonlinear thresholds and interactions, so many familiar preprocessing steps will add little.

One issue comes before transformation: **observed full-day weather is generally unavailable before departure**. Daily maximum/minimum temperature, total precipitation, and daily average wind can contain observations from after the flight. Your inputs meet the stated prediction constraint only if these are forecasts available at the prediction cutoff, or summaries of observations available by then. Transforming retrospective daily weather cannot fix that leakage. If these are retrospective observations, keep the reported scores as retrospective benchmarks and establish a separate, predeparture-valid benchmark.

### 1. Recommended transformations, in priority order

Keep existing columns unless their representation is being replaced. Redundancy can be evaluated during your later feature-selection stage.

The F1 estimates below are **unmeasured hypotheses**, expressed as absolute changes from `0.3567`: `+0.005` means about `0.3617`. They are plausible experiment ranges, not confidence intervals, and **must not be added together**. With these data alone, nobody can reliably predict the size or even the sign of a test improvement.

| Priority | Exact transformation and columns | Why it can help LightGBM | Expected test F1 effect |
|---|---|---|---|
| 1 | Replace categorical `CRSDepTime` and `CRSArrTime` with numeric minutes since local midnight. Add scheduled departure/arrival hour. | A numeric split can group nearby times. Currently, `0735` and `0740` are unrelated category values unless the model learns their similarity from outcomes. | **Up**, roughly `0` to `+0.015`; strongest candidate. |
| 2 | Convert numeric identifiers to categorical: airline DOT IDs, flight numbers, airport IDs/sequence IDs, city-market IDs, and WAC codes. | Numeric ordering of IDs is arbitrary. Categorical splits can group identities without relying on arbitrary numeric thresholds. | **Same/up**, roughly `−0.003` to `+0.006`; existing duplicate categorical columns may make the benefit small. |
| 3 | Add directed `route = Origin + "→" + Dest`; optionally add operating-airline–route. | Exposes route-specific behavior directly, saving trees from repeatedly building airport–destination interactions. | **Up**, roughly `−0.003` to `+0.010`. |
| 4 | Add airline-qualified flight identity, such as operating airline + operating flight number. | Flight number alone conflates unrelated flights from different airlines. The composite can capture recurring service patterns. | **Same/up**, roughly `−0.004` to `+0.005`; vulnerable to schedule changes. |
| 5 | Add simple schedule features: departure hour, arrival hour, overnight clock indicator, and elapsed-time/distance combinations. | Supplies useful low-dimensional relationships that otherwise require multiple splits. | **Same/up**, roughly `−0.002` to `+0.005`, beyond priority 1. |
| 6 | Add calendar features: day of year, weekend, major holiday indicators, and signed days around selected holidays. | Trees can isolate holiday windows and seasonal periods with fewer splits. Weekend is mostly redundant with weekday. | **Same/up**, roughly `−0.002` to `+0.004`. |
| 7 | Add weather interactions and explicit destination coverage, preserving missingness. Only use weather available at prediction time. | Products and differences can expose mechanisms that otherwise require deeper interactions. Missing coverage and observed benign weather are different states. | **Same/up**, roughly `−0.003` to `+0.006`. |
| 8 | Add training-learned frequency and schedule-load features. | Supplies pooled information about common services and airport/time demand. | **Uncertain**, roughly `−0.005` to `+0.007`; 2021 traffic changes matter. |
| 9 | Experiment with carefully cross-fitted, smoothed target encodings. | Supplies a compact historical risk estimate, especially for sparse interactions. Native categoricals may already capture most of it. | **Uncertain**, roughly `−0.010` to `+0.010`. |
| 10 | Add cyclic coordinates for time/day of year and wind direction. | Can help around wraparound boundaries, although trees often learn these adequately from raw variables. | **Mostly same**, roughly `−0.002` to `+0.003`. |

Avoid spending effort on standard scaling, normalization, log transforms of nonnegative weather/distance, or blanket one-hot encoding. Trees generally gain little from monotonic rescaling; one-hot encoding also gives up LightGBM’s native category grouping. Coarse bins can discard useful resolution.

### 2. Categorical encoding

Start with **native categorical encoding**, then compare additional encodings on validation.

| Column/group | Recommended starting representation | Main concern |
|---|---|---|
| `Origin`, `Dest`, airline identifiers, state/city fields | Native categorical | Airports with 18 or 276 values are quite manageable for LightGBM. |
| Airport numeric IDs, sequence IDs, city-market IDs, WAC | Replace numeric representation with categorical | Sequence revisions can create unseen identities; stable airport codes provide continuity. |
| Flight numbers | Replace integer representation with categorical; add airline-qualified flight identity | Numbers are not quantities, and service assignments change. |
| Directed route | Native categorical | Rare and unseen routes need broader airport/airline features as fallback. |
| Airline–route | Native categorical experiment | More sparse than route alone. |
| `Tail_Number` | Native categorical initially, **provided assignment is known at prediction time** | Fleet turnover, reassignment, and sparse histories can hurt transfer. |
| Frequency encodings | Additional numeric columns | Frequency describes prevalence, not delay risk. |
| Target encodings | Later experiment, with smoothing and temporal cross-fitting | Easy to leak labels or memorize sparse groups. |

Do not assume that a tail number recorded in the final flight record was the tail assigned at your prediction cutoff. Confirm that availability separately.

Use consistent categorical labels across splits. One straightforward policy is a vocabulary learned from training, with unseen values mapped to missing:

```python
for col in categorical_columns:
    dtype = pd.CategoricalDtype(categories=train[col].dropna().unique())
    train[col] = train[col].astype(dtype)
    valid[col] = valid[col].astype(dtype)
    test[col] = test[col].astype(dtype)
```

For composites, construct the strings before applying this policy. Unknown routes should still have their known origin, destination, and airline features available.

LightGBM already regularizes categorical splits. With fixed hyperparameters, inspect the existing settings for `cat_smooth`, `cat_l2`, `min_data_per_group`, and leaf-size constraints; changing them would be a separate model experiment.

**Frequency encoding — learned from training**

For each selected category \(g\), compute `count(g) / number_of_training_rows`. Fit the mapping on 2018–2019 and apply it unchanged to validation/test; unseen values receive zero. Add it alongside the native category.

This measures frequency in **your sampled table**, not necessarily national traffic or airport capacity.

**Target encoding — learned from training labels**

Use a smoothed mean:

\[
TE(g)=\frac{s_g+\alpha p}{n_g+\alpha},
\]

where \(s_g\) is delayed-flight count, \(n_g\) is flight count, and \(p\) is the historical global delay rate.

For training features, use expanding chronological folds:

1. Build mappings from earlier dates only.
2. Encode the next block of dates.
3. Give groups without history the earlier global prior.
4. After constructing training features, fit a final mapping on all 2018–2019 rows for validation and test.

For the earliest block, use a predetermined prior or reserve an initial history period. Do not calculate its prior from future training labels. Split on dates so flights from one day do not encode each other.

Use broader fallback groups—for example, airline–route → route → global mean—and retain support counts. Avoid unsmoothed tail/flight means. Never update these mappings with validation/test labels.

### 3. Derived features worth testing

Here, **learned** means a mapping or statistic estimated from training. Row-level arithmetic and calendar rules require no fitting.

| Family | Concrete additions | Learned? | Assessment |
|---|---|---|---|
| Calendar | `day_of_year`, `is_weekend`; signed days before/after Thanksgiving and Christmas; selected holiday/observed-holiday flags | No | Holiday travel effects may span several days. Use rule-based dates, including the actual policy for observed holidays. |
| Calendar cycle | `sin/cos(2π × day_of_year / days_in_year)` | No | Optional; keep numeric calendar features. |
| Schedule | Departure/arrival local minute and hour; minute within hour; `arr_clock_before_dep_clock` | No | The last feature is a clock comparison, **not** proof of an overnight flight. |
| Schedule | `CRSElapsedTime / Distance`, or `Distance / (CRSElapsedTime / 60)` | No | Scheduled pace captures block-time structure; it is not aircraft airspeed. Guard zero denominators. |
| Route | Directed route; operating-airline–route; same-state indicator | No | Same-state is weak but cheap. Do not infer geographic distance or bearings from airport codes. |
| Schedule relative to route | `CRSElapsedTime − training median elapsed time for route`; optionally airline–route | **Yes** | Possible proxy for relative schedule padding. It also captures equipment and timetable changes. |
| Historical demand | Counts/frequencies by origin × departure hour × weekday, and route frequency | **Yes** | A stable historical demand proxy; not a real-time congestion measure. |
| Weather | Temperature range `tmax − tmin`; `tmin <= 0`; precipitation × freezing indicator | No | Freezing precipitation proxy, not a direct measurement of icing or snowfall. |
| Weather | Precipitation × wind speed; snow depth × freezing indicator | No | Low-order interactions can save tree depth. Snow depth measures accumulated ground snow, not current snowfall. |
| Weather | Wind components `speed × sin(direction)` and `speed × cos(direction)` | No | Captures circular direction and magnitude. Without runway orientation, these are not crosswind/headwind. |
| Weather anomaly | Temperature, pressure, or wind minus training airport–month mean/median | **Yes** | Can express unusual weather relative to local conditions. Use airport/global fallbacks. |
| Destination coverage | `dest_in_scope`; optional per-variable missing indicators | No | Separates structural lack of destination coverage from individual missing measurements. |
| Two-airport weather | Destination minus origin temperature/pressure; both-airports precipitation flag | No | Preserve missing when destination weather is unavailable. Likely modest benefit. |

Apply weather calculations separately to `origin_*` and `dest_*`. Keep missing wind direction missing; do not replace it with `0°`, which means north. Convert `dest_snow_unknown` from an object categorical to nullable boolean or numeric `0/1/NaN`, preserving its missing values.

A threshold flag such as `prcp > 0` is usually redundant: LightGBM can make that split itself. Prioritize **interactions and local anomalies** over dozens of hand-picked threshold flags. Airport-specific temperature and wind effects are plausible; airport × weather interactions may help if tree depth limits their discovery.

For learned numeric statistics, the final mappings must use training only. For strict chronological evaluation inside training, construct them with the same expanding-fold procedure used for target encoding.

**Schedule congestion needs a separate availability check.** If you possess the full schedule snapshot available before the prediction cutoff, derive counts of scheduled departures near departure time and arrivals near arrival time. Future scheduled flights are usable because their schedules are already known. However:

- Counting rows from a completed-flight table may reveal which scheduled flights ultimately operated.
- Your 18-origin sample gives incomplete airport movements, especially inbound traffic.
- Counting validation/test rows is justified only when those rows represent the schedule information available at prediction time, not merely the evaluation cohort.

Without that assurance, use historical training counts and label them historical demand proxies.

### 4. Time representation, midnight, and time zones

Parse HHMM arithmetically; dividing by 100 is wrong because `0730` means 450 minutes, not 7.30 hours.

```python
def parse_hhmm(series):
    x = pd.to_numeric(series.astype("string"), errors="raise").astype("int64")
    valid = x.eq(2400) | (
        x.between(0, 2359) & x.mod(100).lt(60)
    )
    if not valid.all():
        raise ValueError("Invalid scheduled HHMM value")

    day_carry = x.eq(2400).astype("int8")
    minute = ((x // 100) * 60 + x % 100) % 1440
    return minute.astype("int16"), day_carry

for prefix, source in [("dep", "CRSDepTime"), ("arr", "CRSArrTime")]:
    df[f"{prefix}_minute"], df[f"{prefix}_2400_carry"] = parse_hhmm(df[source])
    df[f"{prefix}_hour"] = (df[f"{prefix}_minute"] // 60).astype("int8")
```

Here, `dep_minute` and `arr_minute` replace the original HHMM categorical columns. Preserve the `2400` carry according to the source’s date convention.

Construct the departure service date from `Year`, `Month`, and `DayofMonth`. `CRSDepTime` and `CRSArrTime` are airport-local clocks, whereas `CRSElapsedTime` is elapsed minutes. Therefore:

- Do **not** calculate duration as arrival clock minus departure clock.
- Do **not** declare every `arr_minute < dep_minute` flight overnight.
- Do **not** assign the arrival timestamp to the departure date automatically.

Exact arrival dates and UTC timestamps require airport time zones and date-specific daylight-saving rules, which your listed columns do not provide. With the existing columns alone, retain both local times and scheduled elapsed time.

You can optionally test the circular clock discrepancy:

```python
df["clock_offset_mod_1440"] = (
    df["arr_minute"] - df["dep_minute"] - df["CRSElapsedTime"]
) % 1440
```

It describes the implied local-clock offset modulo one day; it does not recover a unique time zone or arrival date. Route identity may already contain most of this information.

Also audit the destination-weather join: weather on the departure service date can differ from weather on the destination’s local arrival date.

### 5. Hidden information and transfer to 2021

Several representation issues matter here:

- **HHMM categoricals hide chronological proximity.** This is the clearest transformation opportunity.
- **Numeric identifiers imply meaningless order.** Flight numbers and airport IDs should not be treated as measurements.
- **A category per tail or service can memorize historical assignments.** New tails, revised flight numbers, airline changes, and airport sequence revisions reduce transfer.
- **`Year` cannot learn extrapolation.** With only 2018 and 2019, a tree usually sends 2021 down the same branch as the latest training year. A numeric date trend has the same limitation.
- **Destination weather absence is mostly structural.** Preserve NaNs and distinguish coverage; filling with zero would assert dry, calm, zero-temperature conditions.
- **Daily averages hide event timing and severity.** Daily precipitation cannot identify whether rain occurred during the flight window; average wind hides gusts. No transformation can recover unobserved hourly conditions.
- **2018–2019 traffic patterns may be poor proxies for 2021.** Frequency, congestion, tail effects, and historical target encodings are especially exposed.
- **Validation and test differ in season and prevalence.** The validation delay rate is 13.6%, versus 19.4% in test. A validation-optimal F1 threshold may transfer imperfectly even if ranking improves.

Keep the prescribed threshold procedure. Do not adjust it using test prevalence or test outcomes. Likewise, improvement in validation log loss or AUC does not guarantee improvement in thresholded F1.

### 6. How I would run the experiments

Use cumulative validation experiments in this order:

1. Parsed schedule times.
2. Categorical identifier corrections.
3. Directed route and qualified flight identities.
4. Small calendar and schedule feature set.
5. Valid weather interactions and coverage features.
6. Historical statistics and frequencies.
7. Target encodings.

Choose among these using validation, then evaluate the selected pipeline on the fixed test set. Repeatedly choosing transformations from test F1 turns the test set into another validation set.

My strongest expectation is a gain from **numeric scheduled times**. Route features are the next most promising. Most remaining transformations will probably have small effects individually, and historical encodings could hurt under the 2021 shift. Treat every numerical range above as a hypothesis to test, not a promised improvement.

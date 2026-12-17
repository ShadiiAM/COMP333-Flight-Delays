I would use **a leakage and redundancy audit, followed by a small number of grouped ablation experiments**. I would not run exhaustive selection or choose a feature count in advance.

Your results suggest that the 30-feature list preserves much of the predictive information, but they do not establish that either list is better: its validation F1 is only **0.0006 below** the 69-feature model. Feature selection may simplify this pipeline without improving F1.

The most important unresolved issue is weather availability. **Realized full-day weather summaries generally are not known before departure.** If these columns contain that day’s eventual maximum temperature, total precipitation, or average wind, they violate your prediction-time constraint. They need forecasts issued before departure, or observations accumulated only up to the prediction cutoff. This affects the validity of the existing scores as well as feature selection.

## 1. Methods I would use

| Method | Use here |
|---|---|
| **Filter: availability, constants, duplicates and FDs** | First pass. Removes invalid or unnecessary inputs without fitting models. |
| **Filter: correlation or mutual information** | Diagnostic only. Correlated features can provide different useful splits; marginal association misses interactions. |
| **Embedded: LightGBM gain importance** | Use to identify groups worth investigating. Do not interpret low gain as proof that a feature is useless. Correlated variables divide importance, and variables with many possible splits can receive inflated importance. |
| **Grouped permutation importance** | Measure importance on held-out chronological data. Permute related columns together where appropriate, because individual permutation can hide redundancy. |
| **Wrapper: grouped ablation** | Main empirical selection method. Remove or add meaningful groups and retrain. |
| **Exhaustive search, unrestricted RFE or forward selection** | Avoid. They require many fits and create too many opportunities to overfit validation. |

An FD establishes that a feature adds no new information **given its determinant**. It does not establish that it cannot help a finite tree model: a state variable, route category, or temperature range can make a useful relationship easier to learn.

Consequently, I would remove obvious duplicate representations initially, then allow a few deliberately chosen engineered representations back into the experiments.

With fits taking three minutes, roughly **8–12 planned fits** is reasonable. The larger constraint is repeated reuse of validation, rather than computation.

## 2. Candidate-by-candidate decisions

Here, “keep” means **include in the first defensible candidate**, not “proven indispensable.”

### Keep initially

| Columns | Reason and conditions |
|---|---|
| `month`, `day_of_month`, `day_of_week` | Known calendar information; potentially useful seasonal and weekly patterns. |
| `airline_code`, `Operating_Airline` | Marketing and operating carriers describe different aspects of service. |
| `Operated_or_Branded_Code_Share_Partners` | Potentially useful service relationship. No FD making it redundant was supplied. |
| `origin_airport`, `dest_airport` | Main airport representations. Destination cardinality of 276 is reasonable here. |
| `crs_dep_min`, `crs_arr_min` | Scheduled departure and arrival times. |
| `crs_elapsed_min`, `distance_mi` | Related, but scheduled duration includes information beyond physical distance. |
| `days_to_holiday`, `day_of_year` | Holiday proximity and finer seasonal position. Check how signed holiday distance is defined. |
| `origin_day_departures`, `origin_hour_departures`, `dest_day_arrivals_from_scope` | Keep **only if calculated from a schedule available at prediction time**. Realized operated-flight counts can reveal cancellations or other later events. |
| `origin_tmax_c`, `origin_tmin_c`, `origin_tavg_c`, `origin_prcp_mm`, `origin_snow_depth_mm`, `origin_wind_speed_kmh`, `origin_wind_dir_deg`, `origin_pressure_hpa`, `origin_snow_unknown` | Keep initially **only with valid prediction-time provenance**. Compare correlated temperature variables as a group later. |
| Corresponding nine `dest_*` weather columns | Same availability condition. High missingness alone is insufficient reason to discard them: they can help the approximately 18.7% of flights with coverage. |

For destination weather, distinguish **outside the covered airports** from **missing weather within coverage** when auditing data quality. LightGBM can use missing values, but those two cases have different meanings.

Wind direction has a circular boundary at 0°/360°. Raw degrees are usable by trees, though a sine/cosine representation is a reasonable later experiment.

### Drop from the first candidate

| Columns | Decision and reason |
|---|---|
| `year` | Drop. A tree cannot extrapolate a learned year trend from 2018–2019 into 2021. It may instead encode training-era differences that transfer poorly. |
| `Quarter` | Drop; determined by `month`. |
| `DOT_ID_Marketing_Airline`, `IATA_Code_Marketing_Airline` | Drop after verifying `airline_code` is the renamed marketing airline. |
| `DOT_ID_Operating_Airline`, `IATA_Code_Operating_Airline` | Drop; keep `Operating_Airline`. |
| `OriginAirportID`, `OriginAirportSeqID`, `OriginCityMarketID`, `OriginCityName`, `OriginState`, `OriginStateFips`, `OriginStateName`, `OriginWac` | Drop initially; keep `origin_airport`. State/city groupings could still help a constrained model, so this is a simplification decision, not a claim of zero predictive usefulness. |
| `DestAirportID`, `DestAirportSeqID`, `DestCityMarketID`, `DestCityName`, `DestState`, `DestStateFips`, `DestStateName`, `DestWac` | Drop initially; keep `dest_airport`. Geographic groupings might help rare or unseen destinations and can be reconsidered if that problem is material. |
| `Flight_Number_Marketing_Airline`, `Flight_Number_Operating_Airline` | Drop initially. Roughly 7,000 values, no meaningful numeric ordering, and flight numbers can change meaning across years. They might carry useful service identity, but require an explicit categorical experiment. |
| `Tail_Number` | Drop. Aircraft assignments can change before departure, and individual aircraft effects may transfer poorly. Its availability at the chosen prediction cutoff also needs verification. |
| `DepTimeBlk`, `ArrTimeBlk` | Drop; coarser representations of retained schedule times. |
| `DistanceGroup` | Drop; determined by retained distance. |
| `origin_season`, `dest_season` | Drop if they are ordinary calendar seasons. `month` supplies the information; destination missingness does not require a duplicate season variable. |
| `crs_dep_hour`, `crs_dep_minute`, `crs_arr_hour`, `crs_arr_minute` | Drop initially; recoverable from scheduled minutes. Hour can be reconsidered as a useful coarse representation. |
| `dep_hour_sin`, `dep_hour_cos`, `month_sin`, `month_cos` | Drop initially. Trees do not require cyclic encoding; whether these improve boundary behavior is empirical. |
| `is_weekend` | Drop; determined by `day_of_week`. |
| `route` | Drop initially; determined by the airport pair. **A worthwhile add-back experiment**, because a route category can make interactions easier to learn. Cardinality 1,241 is not automatically excessive. |
| `origin_freezing_precip`, `dest_freezing_precip` | Drop initially; engineered interactions from underlying weather. Verify missing destination weather is not silently treated as confirmed absence of freezing precipitation. |
| `max_prcp_mm`, `max_snow_depth_mm` | Drop initially; summaries of retained weather. Verify missing-destination behavior. |
| `origin_temp_range_c` | Drop initially; determined by maximum and minimum temperature. Worth testing because trees may benefit from the explicit difference. |
| `origin_tmax_anomaly_c` | Drop initially. Requires an audited reference climatology; any learned reference must use training data or an independently available historical source. Potentially useful later. |
| `dest_in_scope` | Drop initially if scope is fixed and determined by `dest_airport`. Retain it for coverage diagnostics. |

**There is a profiling inconsistency to resolve:** an exact `dest_airport → DestAirportSeqID` dependency cannot hold in the profiled training table if there are 276 destination airports and 302 sequence IDs. Airport sequence IDs can change over time. Recheck this dependency on the actual modeling table. I would still omit sequence IDs because the airport code is the more transferable representation.

Also, **none of the supplied profiles establishes a near-constant feature**. Two distinct values do not imply near constancy. Inspect frequencies before applying that label, especially to snow and freezing indicators; rare weather can still matter.

## 3. Concrete proposed list

My first candidate has **35 columns**, conditional on the weather and traffic-count availability audits passing:

```python
schedule_features = [
    "month", "day_of_month", "day_of_week",
    "airline_code",
    "Operated_or_Branded_Code_Share_Partners",
    "Operating_Airline",
    "origin_airport", "dest_airport",
    "crs_dep_min", "crs_arr_min",
    "crs_elapsed_min", "distance_mi",
    "days_to_holiday", "day_of_year",
]

traffic_features = [
    "origin_day_departures",
    "origin_hour_departures",
    "dest_day_arrivals_from_scope",
]

weather_suffixes = [
    "tmax_c", "tmin_c", "tavg_c",
    "prcp_mm", "snow_depth_mm",
    "wind_speed_kmh", "wind_dir_deg",
    "pressure_hpa", "snow_unknown",
]

weather_features = [
    f"{airport}_{suffix}"
    for airport in ["origin", "dest"]
    for suffix in weather_suffixes
]

features_35 = schedule_features + traffic_features + weather_features
assert len(features_35) == 35
```

These names can be retained only if they represent valid predeparture inputs. Replacing realized weather with forecast weather requires **retraining and remeasuring every relevant baseline**.

If valid weather is unavailable, the defensible fallback is the **17 schedule/traffic features**. If traffic counts also fail the audit, use the **14 schedule features**.

I would test variants in this order, using training-era chronological development folds first:

1. **35-feature candidate** against the existing 69-feature reference, on identical eligible inputs.
2. **35 + `route`**: test whether explicit route identity helps.
3. Best preceding candidate **+ `origin_temp_range_c` and the four cyclic columns**: a small representation add-back, motivated partly by your earlier transformation result.
4. Best candidate **without the nine destination-weather columns**: assess their incremental value and coverage dependence.
5. Best candidate **without the three traffic counts**: assess whether their value survives the large change in flight activity.
6. If needed, one temperature-group simplification, such as retaining `tavg_c` while removing `tmax_c` and `tmin_c` at both airports.

This is a testing order, **not a predicted performance ranking**. Once results are effectively tied, prefer the simpler candidate. Do not continue adding experiments just because none has produced a win.

For LightGBM, convert the object-valued destination snow flag to a supported nullable numeric representation, preserving missingness:

```python
# Appropriate if nonmissing values are actual Python booleans.
X["dest_snow_unknown"] = (
    X["dest_snow_unknown"].astype("boolean").astype("float32")
)
```

Use consistent categorical labels across splits. Do not independently assign integer category codes in train and validation.

## 4. Validation and temporal stability

### Keep feature decisions away from test

The test set has already been inspected through the reported scores. It can still serve as a final comparison, but it is no longer completely unseen. **Do not use those test differences to choose the next list.**

I would use this process:

1. **Develop the shortlist inside 2018–2019**, with expanding chronological folds. For example, train through June 2019 and score July–September; then train through September and score October–December. Earlier folds can add seasonal coverage.
2. Within each development fold, separate the data used for early stopping and threshold tuning from the later block used to compare feature lists.
3. Take only the reference and one or two shortlisted candidates to **Jan–Jun 2021 validation**. Choose features, boosting iteration and threshold there.
4. Freeze the full procedure, then evaluate **Jul–Dec 2021 test once**, reporting every preregistered final comparator.

The development folds need not retain the full training window; their purpose is to test selection decisions chronologically. The final models should use your specified 2018–2019 training rows.

Threshold tuning itself consumes validation information. For a stronger estimate of selection performance, use chronological cross-fitting within Jan–Jun 2021, or reserve an earlier part for stopping/threshold tuning and a later part for comparison. That sacrifices data and introduces seasonal differences, so report the arrangement explicitly.

For every candidate, tune its own threshold using validation:

```python
import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score

precision, recall, thresholds = precision_recall_curve(y_val, p_val)
f1 = (
    2 * precision[:-1] * recall[:-1]
    / np.maximum(precision[:-1] + recall[:-1], 1e-12)
)
threshold = thresholds[np.argmax(f1)]

# Only after the feature list and procedure are frozen:
test_f1 = f1_score(y_test, p_test >= threshold)
```

Because delay prevalence changes from **13.6% in validation to 19.4% in test**, the validation-optimal F1 threshold may transfer imperfectly. Feature selection cannot guarantee a solution to that shift.

### Check stability at several levels

- **Input stability:** monthly distributions, weather missingness, destination coverage, unseen airline/airport/route categories, and traffic-count changes.
- **Predictive stability:** monthly F1, precision, recall, PR-AUC and calibration. Also examine covered versus uncovered destinations and common versus rare routes.
- **Selection stability:** compare grouped permutation importance and ablation effects across chronological folds. Prefer groups with consistently useful effects over a group that wins once.
- **Uncertainty:** use paired block bootstrap comparisons, resampling calendar days or weeks. Flights share weather and operational conditions, so independent flight-level resampling can understate uncertainty.

For permutation importance, tune the threshold on the unpermuted tuning data and **hold it fixed during permutation**. Permute related inputs together when measuring their joint contribution. Treat the results as diagnostics: arbitrary permutations can create unrealistic airport/weather combinations.

Use Jan–Jun 2021 for preselection stability checks. Jul–Dec stability analyses belong to the final report and must not trigger another selection round.

## 5. Expected test F1

**I cannot credibly predict an improvement from the supplied profiles.**

If the existing inputs pass the availability audit, my working expectation for the 35-feature candidate is **roughly 0.36 test F1**, close to both:

- 69 features: **0.3618**
- 30 features: **0.3601**

I would expect any improvement to be modest, and a small decrease is plausible. That is a qualitative expectation, not a confidence interval or measured result.

If the existing weather uses realized full-day observations, those scores describe a different information setting. After removing or replacing that weather, **I would not assign a numerical F1 forecast without running the corrected experiment**. The main deliverable should be a smaller, prediction-time-valid feature set with stable validation performance—not a promised test-score increase.

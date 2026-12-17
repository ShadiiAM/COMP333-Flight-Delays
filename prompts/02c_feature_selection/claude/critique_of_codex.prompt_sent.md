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

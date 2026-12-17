# Critical review of the other assistant's feature-selection answer

## 1. Correct and important recommendations

| Recommendation | Why it is right |
|---|---|
| **Drop `year`** | Training has only 2018 and 2019, and validation and test are all 2021. A tree sends every 2021 row down the "≥ 2019" branch, so `year` silently treats 2021 as 2019. It cannot extrapolate, it only stores training-era differences. |
| **Remove FD duplicates** (airport IDs, city, state, WAC, DOT/IATA airline codes, `Quarter`, `DepTimeBlk`, `ArrTimeBlk`, `DistanceGroup`, `is_weekend`) | These add no information given their determinant. They only split gain importance and add noise. |
| **Catch the `DestAirportSeqID` inconsistency** | The table shows 276 `dest_airport` values but 302 `DestAirportSeqID` values, so `Dest → DestAirportSeqID` cannot be exact as claimed. This is a real error in the stated FDs. |
| **Drop `Tail_Number`** | 6,380 levels, and in BTS it is the aircraft that actually flew. It is not reliably known at booking time. |
| **Question how the traffic counts were built** | If `origin_day_departures` and the other counts were computed after cleaning removed cancelled or diverted flights, they count realized operations. That is leakage, because cancellations correlate with delay days. This is one of the most important points in the answer. |
| **Grouped ablation as the main wrapper, a small budget of fits, no RFE or exhaustive search** | Fits take about 3 minutes. The real constraint is how many times the validation set is reused, and this plan respects that. |
| **Treat the 0.0006 validation gap between the 69 and 30 lists as a tie** | Correct. Neither list is shown to be better. |
| **Threshold transfer under prevalence shift** (13.6% delayed in validation vs 19.4% in test) | This is probably a bigger driver of test F1 than any feature choice. Flagging it is important. |
| **Paired bootstrap by day or week, not by flight** | Flights on the same day share weather and congestion, so flight-level resampling understates uncertainty. |
| **Separate "destination outside the 18 airports" from "weather missing within coverage"** | The data supports this. `dest_wind_dir_deg` is 84.87% null while the other dest columns are 81.33%, so there is extra in-coverage missingness. |
| **Don't call binary columns "near-constant" without checking frequencies** | Correct caution. |
| **Consistent category mappings across splits** | Necessary with LightGBM native categoricals. |

## 2. Wrong, risky or unsupported recommendations

1. **It treats the day's weather as a violation of the task's own rules.** The question explicitly lists "the day's weather at the origin airport and (when available) the destination airport" as an allowed input. The realized-vs-forecast concern is worth one paragraph in the report as a stated limitation (a "perfect daily forecast" assumption). The answer instead makes the whole recommendation conditional on an audit that the course spec has already settled. It also suggests retraining every baseline on forecasts. That is out of scope and makes the answer less actionable.

2. **It drops exactly the features that carry the only measured gain.** The core-transformations step (cyclic hour and month, weekend, temperature range, parsed times) raised validation F1 from 0.3317 to 0.3360. That is the only improvement in the table larger than noise. The answer's base list removes `dep_hour_sin/cos`, `month_sin/cos`, `origin_temp_range_c` and the hour columns, and only brings them back in experiment 3. Starting from a list that discards the only empirical evidence is backwards.
   - Caveat: the gain may come from the parsed times (`crs_dep_min`, which it keeps) rather than the cyclic encodings. That ambiguity is a reason to test the split, not to drop them by default.

3. **It keeps `day_of_year` and `day_of_month` as uncontroversial.** With only two training years, `day_of_year` has about 9,700 rows per value: 3.5M rows over 730 days is about 4,850 flights per day. With 255 leaves and a minimum of 1,000 rows per leaf, the model can isolate individual calendar dates. It will then memorize specific 2018/2019 storms or meltdowns that will not recur on the same date in 2021. This is a clear "does not transfer" risk, and `days_to_holiday` plus `month` already cover the legitimate seasonal signal. `day_of_month` carries the same risk to a lesser degree.

4. **It keeps `Operated_or_Branded_Code_Share_Partners` because "no FD was supplied."** Its values (`AA`, `AA_CODESHARE`, …) look like a function of marketing airline plus whether the operating airline equals it. It is very likely redundant given `airline_code` and `Operating_Airline`. This should be checked with a one-line FD test, not kept by default.

5. **It drops `origin_freezing_precip`, `max_prcp_mm` and `max_snow_depth_mm` as "summaries."** That is defensible, but these columns have **0% nulls**, while `dest_*` is 81% null. If they combine origin and destination, they are the only destination-aware weather signal for in-scope rows that LightGBM can use without the missing-value path. They deserve a test, not a silent drop. The answer is right that NaN-to-0 coding of `dest_freezing_precip` needs verifying.

6. **Its development-fold plan contradicts its own fit budget.** Expanding chronological folds inside 2018–2019, times 6 variants, times a separate stopping/threshold block, is well beyond "8–12 fits." Those folds also cannot show the 2019→2021 regime change, which is the transfer that matters here. They add cost without testing the right shift.

7. **It says route cardinality (1,241) "is not automatically excessive."** That is true in general, but LightGBM's native categorical splits on high-cardinality columns are a known overfitting source. The answer does not mention `cat_smooth`, `min_data_per_group` or `max_cat_threshold`. The hyperparameters are fixed, so this argues for caution with `route` and `dest_airport`.

8. **Minor issues:**
   - The `astype("boolean")` snippet fails if `dest_snow_unknown` holds the strings `"True"` and `"False"`. The object dtype suggests it might. The answer hedges on this, but a robust `.map({"True":1.0, "False":0.0, True:1.0, False:0.0})` would have been better.
   - Keeping all three of `tmax`, `tmin` and `tavg` at both airports is acceptable, but it contradicts the answer's own redundancy-pruning logic.

## 3. Important points it missed

- **Adversarial validation.** This is the standard tool for the question's "does not transfer to 2021" item. Train a classifier to separate 2018–19 rows from Jan–Jun 2021 rows and inspect which features separate them. Likely candidates are traffic counts (2021 H1 traffic was much lower), `Operating_Airline` (regional carriers that ceased or merged), flight numbers and `route`. It needs no labels and does not touch the test set.
- **Category drift in carriers.** Some of the 26 operating carriers in training no longer operate in 2021, and the marketing-carrier set may have changed. LightGBM routes unseen or empty categories to a default side. This should be quantified: what share of 2021 rows have a carrier, airport or route rare or unseen in training.
- **Early stopping also consumes validation.** The number of trees, the threshold and the feature choice are all tuned on Jan–Jun 2021. Validation F1 is therefore optimistically biased for every candidate. This is a reason to prefer simpler lists on ties.
- **The validation half-year is the low-delay season of a recovery year.** Its prevalence is 13.6% vs 19.4% in test, and Jul–Dec 2021 had well-known summer operational meltdowns. Validation-based feature decisions may favour features that matter in calm conditions, such as schedule and carrier, over weather and congestion. This should be stated as a limitation.
- **The simplest strong comparator is already measured.** The 30-feature list nearly matches 69 features. The cheapest experiment is to take the 30-list, add the transformations that showed a gain, and compare. The answer builds a new 35-list from scratch instead.
- **Scope note.** Origin covers only 18 airports. The model is only valid for departures from these airports, so `origin_airport` effects say nothing about the wider network.

## 4. Merged final recommendation

1. **Weather:** accept the day's weather as allowed by the task spec. State in the report that this assumes a perfect daily forecast and that real-time performance would be lower.
2. **Audit first, with no model fits:**
   - Verify `dest_airport → DestAirportSeqID` and `Operated_or_Branded… ← (airline_code, Operating_Airline)`.
   - Confirm traffic counts are computed from all scheduled flights, including cancelled ones. If not, recompute them or drop them.
   - Fix the `dest_snow_unknown` dtype.
   - Run adversarial validation (2018–19 vs Jan–Jun 2021) to flag drifting features.
3. **Always drop:**
   - `year`
   - all FD duplicates (geography, airline IDs/codes, `Quarter`, `DepTimeBlk`, `ArrTimeBlk`, `DistanceGroup`, `is_weekend`)
   - `Tail_Number` and both flight-number columns
   - `day_of_year`
4. **Base candidate A (~30 columns):**
   - Calendar: `month`, `month_sin`, `month_cos`, `day_of_week`, `days_to_holiday`
   - Carrier: `airline_code`, `Operating_Airline`
   - Airports: `origin_airport`, `dest_airport`, `dest_in_scope`
   - Schedule: `crs_dep_min`, `crs_arr_min`, `dep_hour_sin`, `dep_hour_cos`, `crs_elapsed_min`, `distance_mi`
   - Origin weather: tmax, tmin, prcp, snow depth, wind speed, pressure, `origin_temp_range_c`, `origin_freezing_precip`
   - Destination weather: tmax, tmin, prcp, snow depth, wind speed
   - Traffic counts, if the audit passes
5. **Ablations, in this order** (one fit each on Jan–Jun 2021, about 7 fits in total):
   1. A vs the measured 69 and 30 lists.
   2. A minus the cyclic columns.
   3. A plus `route`.
   4. A minus traffic counts.
   5. A minus destination weather.
   6. A plus `day_of_month`.
   7. A plus `max_prcp_mm` and `max_snow_depth_mm`.
   
   Accept a change only if it gains more than about 0.002 F1 on validation with a day-block bootstrap, and prefer fewer features on ties.
6. **Stability checks:**
   - Monthly validation F1, PR-AUC and calibration for the chosen list.
   - Grouped permutation importance on 2018–19 holdout vs Jan–Jun 2021, with the threshold fixed.
   - Report PR-AUC alongside F1, since PR-AUC does not depend on the threshold.
7. **Test once** with the frozen list and threshold. Report every preregistered comparator.
8. **Expected test F1:** about 0.360–0.364, statistically indistinguishable from 0.3618 (69 features) and 0.3601 (30 features). Gains of about ±0.003 are within noise. The real benefit is a smaller, leakage-audited, transferable feature set, not a higher score. If the traffic-count audit forces recomputation, all three numbers may shift.

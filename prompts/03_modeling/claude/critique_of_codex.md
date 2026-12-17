# Critical review of the other assistant's answer

## 1. Correct and important recommendations

| Point | Why it matters here |
|---|---|
| **Weather leakage check first** | Daily max/min temperature, total precipitation and snow are usually end-of-day observations. A 6 a.m. flight "knowing" the day's total precipitation is post-departure information. This is the most consequential validity issue in the setup. The fix is forecasts, observations up to a cutoff (e.g. the previous day), or an explicit "perfect weather forecast" assumption stated as an upper bound. |
| **Always-delayed baseline ≈ 0.325 on test** | The arithmetic is correct: 2·0.194/1.194. It shows the current 0.36–0.37 is only about 4 points above a trivial rule, which reframes the whole project. |
| **No SMOTE; log loss plus threshold tuning as the default** | 18 % positives with 3.5 M rows is not severe imbalance. SMOTE on mostly categorical, schedule and weather data creates impossible flights and adds cost for no expected gain. |
| **Retune the threshold for every weighted model; don't use the 4.5 ratio blindly** | Much of the effect of `scale_pos_weight` is a score shift that threshold tuning already captures. |
| **`bagging_freq` must be > 0** | This is a real and common bug. With the default `bagging_freq=0` (`subsample_freq=0` in the sklearn API), `bagging_fraction=0.8` does nothing. Worth checking in the student's code. |
| **The leaf count × `min_data_in_leaf` interaction is the main capacity knob** | This is correct for 3.5 M rows. 255 leaves is high for a signal that only reaches AUC 0.68. |
| **Prevalence formula and the reweighting sensitivity analysis** | The math and code are correct. So is the caveat that it assumes stable class-conditional score distributions. |
| **Do not use the test prevalence (19.4 %) to pick the threshold** | Correct. Doing so is label leakage. |
| **No random split or CV across years** | Correct. Random splits leak shared same-day weather and congestion shocks and future regimes into training, which inflates scores. |
| **Bootstrap by day or week; report sample sizes per subgroup; freeze the threshold for 2020** | All correct. Flights on the same day are strongly correlated, so a naive flight-level CI would be far too narrow. |
| **Monotone calibration does not change max-F1** | Correct, and a useful clarification. |

## 2. Wrong, risky or unsupported points

1. **The "single change" (season-aware threshold validation) does not answer the question.** Question 7 asked which change is most likely to *improve test F1*. The assistant itself says the change "may improve stability more than the headline score." It is a diagnostic, not an improvement. It is also partly at odds with the stated rule that "all model choices must be made on validation." Using 2018/2019 H2 folds to select a threshold is a second validation set and must be disclosed as such.

2. **The historical folds don't measure what they claim.** A model trained on Jan–Jun 2018 only has seen 6 months of data and no H2 season at all. Its threshold behaviour on Jul–Dec 2018 says little about a model trained on two full years. These folds also have no 2018→2021 regime gap, which is the main shift the test set contains.

3. **The fit budget doesn't add up.** 1 + 10 + 1 + "2 temporal stability checks" looks like 14 fits. But each stability check needs refits on several folds, so the real count is more like 18–20.
   - The single CatBoost fit is also risky. On 3.5 M rows with ~300- and ~800-level categoricals, CatBoost on a laptop can take far longer than 3 minutes.
   - A "runtime-limited" CatBoost would likely be under-trained, making the comparison unfair. Either give it a proper budget or drop it.

4. **The direction of the prevalence effect is stated but not applied.** The formula implies that at a fixed threshold, test F1 should be *higher* than validation F1 purely because 19.4 % > 13.6 %. So the val→test gap the student sees is partly mechanical, not model degradation. That deserved an explicit statement.

   The answer also missed a key fact: **training prevalence (18.2 %) is closer to test (19.4 %) than validation is (13.6 %).** The model's raw scores are roughly calibrated to the training prior. A threshold tuned on the low-prevalence validation half-year is therefore the main transfer risk. A threshold chosen on validation reweighted to the training prior (q = 0.182, which is legitimately known) is a defensible alternative to report.

5. **"Inbound-aircraft status" as a future feature.** This is only valid if the prediction cutoff is shortly before departure. The task says "known before departure," so the answer should have tied this to an explicit cutoff, as it correctly did for weather.

6. **The F1 forecast of 0.36–0.40 is plausible but loosely argued.** It is not tied to the prevalence effect or to what removing leaky weather would do. If the weather features are leaky, honest F1 may *fall*, perhaps toward 0.34–0.35. That is a guess, but the downside scenario should have been stated.

## 3. Important points it missed

- **Refit on train + validation before scoring test.** This is, in my judgement, the single change most likely to raise test F1. Jan–Jun 2021 is the only post-COVID data available, and the test is Jul–Dec 2021. Freeze hyperparameters, boosting rounds (scaled up slightly) and the threshold rule on validation, then refit on 2018–2019 plus 2021 H1. You can also up-weight 2021 rows.
  - This is a legitimate "choice made on validation."
  - The catch: the combined training prior changes slightly, so re-derive the threshold through the prevalence-reweighting rule rather than reusing 0.23 blindly.
- **Distribution shift in specific features:**
  - **Scheduled departures per origin/hour.** 2021 schedules were reduced and then recovered. Trees cannot extrapolate, so check whether 2021 values fall outside the 2018–19 range.
  - **`day_of_year` × airport with 255 leaves** can memorise year-specific events from 2018–19, such as particular storms. Try dropping it, or keep only month and holiday distance.
  - **Destination-weather missingness.** Check whether the missing rate differs between periods. If it does, the missingness itself is a shifting feature.
- **Known 2021 H2 operational events.** Spirit in early August 2021, Southwest in October 2021, and American in late October/November 2021 had large staffing-driven meltdowns. No weather or schedule feature can capture them. Monthly and per-airline test reports will likely show these. They help explain a capped F1 and are worth one paragraph in the report.
- **Legitimate lagged-label features.** Recent observed delay rates by origin, airline or route (e.g. trailing 7 or 28 days, lagged at least one day) are known before departure in deployment. They adapt to regime shift, which static features cannot. They must be built strictly from past labels. In my view this is the most promising *feature* change, more so than model tuning.
- **High-cardinality categorical handling in LightGBM.** Destination (~300) and route (~800) as native categoricals can overfit. Tune `cat_smooth`, `min_data_per_group` and `max_cat_threshold`, or use time-ordered target encoding. Route is nearly origin × destination with only 18 origins, so test whether it is redundant.
- **A stronger naive baseline than "always delayed".** For example, the historical training delay rate by airline × origin × departure-hour bucket, thresholded on validation. It shows how much the GBM adds beyond simple lookup tables.
- **Early-stopping and threshold optimism.** Validation is used for early stopping, model selection and the threshold. With 635 k rows the bias is small, but it should be named. Report validation F1 as optimistic.
- **Size of meaningful differences.** Day-clustered bootstrap CIs on F1 will probably be about ±0.005–0.01, which is a guess. Many tuning "wins" will be inside that band.
- **Cheap variance reduction.** Averaging 3–5 seeds of the final LightGBM, or a simple LightGBM + CatBoost average, often adds a few thousandths of AUC at no cost in model-selection risk.

## 4. Merged final recommendation

1. **Fix validity first.** Make the weather features cutoff-safe: previous-day observations or forecasts, or label the current setup an "oracle weather" upper bound and report both versions.
2. **Model:** LightGBM with log loss, no resampling or SMOTE. Set `bagging_freq=1`. Use about 8 random-search fits over `num_leaves` {31–255} × `min_data_in_leaf` {500–5000}, `lambda_l2`, `feature_fraction`, plus categorical smoothing parameters. Do one `scale_pos_weight=2` trial and one logistic-regression baseline. Include CatBoost only if a full fit fits the budget.
3. **Threshold:** Choose the F1-max threshold on validation. Also report the threshold from validation reweighted to the *training* prior (0.182), and check whether the F1 plateau is broad. Never use test prevalence.
4. **Final fit:** Freeze the choices, then **refit on 2018–2019 + Jan–Jun 2021**, optionally up-weighting 2021. Score the test set once.
5. **Features worth one experiment:** lagged recent delay rates by origin/airline, and dropping or coarsening `day_of_year`. Check 2021 range and missingness shift for schedule-volume and weather features.
6. **Report:** Show F1, precision, recall, % flagged and the confusion matrix against the always-delayed (0.325) and lookup-table baselines. Add PR-AUC, ROC-AUC, Brier score with a reliability plot, monthly and per-airline/airport breakdowns with counts, day-clustered bootstrap CIs, and the 2020 stress test with the frozen model and threshold.
7. **Expectation:** Test F1 around 0.37–0.40 if the weather features are kept as is, and possibly lower once they are made leakage-safe. This is a judgement, not a forecast. Larger gains need better predeparture information, not a fancier classifier.

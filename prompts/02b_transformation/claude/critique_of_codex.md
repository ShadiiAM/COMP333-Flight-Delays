# Review of the other assistant's answer

## Summary

The answer is careful, honest about uncertainty, and mostly leak-aware. Its top recommendation is right. Its main weaknesses:

- **Priority 2 is mis-ranked and partly harmful.** It turns ~7,000 flight numbers into native categoricals.
- **It treats `Tail_Number` (6,380 levels) as a native categorical** without much concern.
- **It misses the strongest tail-based schedule features** (aircraft rotation and turnaround).
- **It ignores columns that already exist.** For example, `DepTimeBlk` already provides the hour.
- **Its F1 predictions almost all straddle zero**, so they don't really answer question 6.

---

## 1. Correct and important recommendations

| Recommendation | Why it's right |
|---|---|
| **Parse `CRSDepTime` / `CRSArrTime` into minutes since midnight** (priority 1) | These are 1,252- and 1,400-level categoricals. LightGBM can't exploit the fact that `0735` and `0740` are adjacent, and categoricals with this many levels overfit. A numeric version lets one split express "after 17:00". This is the clearest win. |
| **HHMM arithmetic and the `2400` edge case** | `0730` → 450 minutes, not 7.30. The `parse_hhmm` code is correct and validates its input. |
| **Don't compute duration as arrival clock minus departure clock** | The clocks are in local time zones. `CRSElapsedTime` already holds the true duration. |
| **Weather timing caveat** | Daily `tmax`, `prcp` and wind are observed over the whole day. They can include conditions after departure. Your spec ("the day's weather") allows them, so this isn't a rule violation. It is a real-world validity limitation worth one sentence in your report. It should not block the project. |
| **Keep destination-weather NaNs; never fill with 0** | 81% of rows are structurally missing. Zero would mean "0 °C, dry, calm". Leaving wind direction NaN instead of 0° (north) is also correct. |
| **Convert `dest_snow_unknown` (object) to nullable boolean or 0/1/NaN** | It is currently the only `object` column. It would otherwise be passed as a text categorical, inconsistent with `origin_snow_unknown` (bool). This is a good catch. |
| **Skip scaling, log transforms and one-hot encoding** | All are monotonic or no-ops for trees. One-hot encoding also discards LightGBM's categorical grouping. |
| **Fit learned statistics on 2018–2019 only; use out-of-fold target encoding in training** | This is the standard leakage defence. Splitting folds by date (so same-day flights don't encode each other) is a good detail. |
| **Same-day schedule counts may leak** | If cancelled flights were dropped during cleaning (likely, since `ArrDel15` is null for them), counting rows reveals which flights actually operated. The caveat is correct. |
| **Don't choose transformations by test F1** | Correct. |
| **Validation (13.6%) and test (19.4%) prevalences differ, so the threshold may transfer badly** | Correct and important. See section 3 for what it should have concluded from this. |
| **Destination weather is joined on the departure date** | Red-eye and cross-midnight arrivals get the wrong day's destination weather. This is worth auditing. |

---

## 2. Wrong, risky or unsupported recommendations

### a) Priority 2: converting all numeric IDs to categoricals

**Mostly zero effect:**
- `OriginAirportID`, `OriginAirportSeqID` and `OriginCityMarketID` map one-to-one (or nearly) onto `Origin`, which is already categorical with 18 levels.
- Each `DOT_ID_*` column maps one-to-one onto an airline code that is already categorical.
- Converting duplicates of existing categoricals adds nothing. Redundancy is a job for your feature-selection stage. This item shouldn't be priority 2.

**Risky for flight numbers (7,031 and 7,044 distinct values):**
- The claim that "numeric ordering of IDs is arbitrary" is not true for flight numbers.
- US carriers assign number ranges by type of operation. Regional and express flights typically use 3000–6000-type ranges; low numbers tend to be mainline or flagship trunk routes.
- So the integer form carries real, transferable structure that a few numeric splits can capture.
- A 7,000-level native categorical lets LightGBM memorize individual 2018–2019 flights. Schedules were heavily renumbered by 2021, so this transfers badly.
- **Recommendation:** keep flight numbers numeric. If you want flight identity at all, add it as a training-fitted frequency or out-of-fold target encoding of `Operating_Airline + flight number`, not as a native categorical.

### b) `Tail_Number` as a native categorical "initially"

- At 6,380 levels this is LightGBM's classic overfitting case. Defaults such as `max_cat_threshold`, `cat_smooth` and `min_data_per_group` mitigate it but do not fix it.
- The fleet changed substantially between 2019 and 2021: retirements during COVID, new deliveries, and regional carriers changing contracts.
- Unseen tails become NaN, so the learned per-tail splits simply don't apply at test time.
- The value of a tail number lies in **derived rotation features** (section 3), not in its identity.
- Your rule is "only remove columns if a transformation replaces them". Replacing raw identity with rotation features plus frequency is exactly such a transformation. Leave the final keep-or-drop decision to feature selection.

### c) Adding departure and arrival hour (priorities 1 and 5)

- `DepTimeBlk` and `ArrTimeBlk` already are hourly blocks: 19 levels, mostly one per hour.
- Adding `dep_hour` alongside `dep_minute` duplicates information twice over.
- This is harmless but should be predicted as roughly zero gain. The answer instead counts it toward priority 1's upside.

### d) Expected effects that all straddle zero

- Ranges such as `−0.010 to +0.010` (target encoding) or `−0.005 to +0.007` (frequency features) are honest, but they don't answer "up, down or same, by how much?"
- It never gives a noise floor. For reference, the entire cleaning stage moved F1 by only **+0.0028**.
- With a threshold transferred from a 13.6%-prevalence validation set to a 19.4%-prevalence test set, run-to-run differences of ±0.003 can easily be noise.
- A useful answer would say which changes it expects to be indistinguishable from noise.

### e) `day_of_year` and the calendar features

- `day_of_year` with only two training years invites memorizing specific dates: a particular storm day in 2018, or a 2019 ground stop.
- `Month` and `DayofMonth` already allow some of this, and `day_of_year` makes it easier.
- Holiday-distance features generalize, so prefer them. Treat `day_of_year` as a risk, not a "same/up".

### f) Expanding-window target encoding

This is sound, but it is heavier than a course project needs. With two years of data, the earliest folds have little history. Grouped K-fold out-of-fold target encoding, grouped by date or by week, is simpler and standard. Also, the 2018–19 prior (18.2%) is mis-calibrated for 2021, so encoded values shift with the regime. This makes target encoding the most likely transformation to **lower** test F1.

### g) Minor points

- **`clock_offset_mod_1440`** is essentially the time-zone difference. It is already implied by the route, so expect zero.
- **Cyclic sin/cos features** are nearly useless for trees. It says so, but listing them at all adds clutter.
- **`dest_in_scope` flag** is redundant with the all-NaN pattern in the `dest_*` columns. It is harmless.

---

## 3. Important points it missed

1. **Aircraft rotation features (likely the most predictive derivable features).**
   - Delays propagate along the aircraft's schedule.
   - Sort by `Tail_Number`, date and `dep_minute`, then compute:
     - the aircraft's leg number within the day (among in-scope departures);
     - scheduled ground time since that tail's previous in-scope scheduled arrival, when the previous leg's destination equals this origin;
     - the number of legs the tail has scheduled that day.
   - These use only schedule information, with no labels involved.
   - **Caveats:**
     - Only departures from the 18 scoped airports are in the table, so many previous legs are invisible. Make the feature NaN when the chain is broken.
     - Tail assignment must be known before departure (the assistant raised this, but didn't follow it to these features).
     - If cancelled flights were dropped, the chains reflect operated flights, a mild leak.
   - Predicted effect: **up**, perhaps +0.003 to +0.015. This is the largest uncertain upside.

2. **Regional and codeshare indicator.**
   - `is_regional_operated = Operating_Airline != Marketing_Airline_Network`, or derive it from `Operated_or_Branded_Code_Share_Partners`.
   - Regional operations have systematically different delay behaviour.
   - Trees can partly learn this from `Operating_Airline`, but a binary flag transfers better when contracts change. Expect same or slightly up.

3. **The threshold, not the features, may dominate test F1.**
   - The model is early-stopped on and thresholded with a low-delay, recovering-traffic period (Jan–Jun 2021). Test is summer and autumn 2021, which included major airline operational meltdowns.
   - Track validation **PR-AUC and log loss** alongside F1, so you can tell whether a transformation improved ranking even when F1 moves randomly.
   - Report bootstrap confidence intervals on test F1. Keep the prescribed threshold rule; just measure it honestly.

4. **High-cardinality categoricals as a group.**
   - The overfitting risk applies to `CRSDepTime`, `CRSArrTime`, `Tail_Number`, both flight-number columns, and the proposed route and airline-route composites.
   - The answer treats them case by case and recommends native categoricals for most.
   - A simpler policy: native categoricals for fewer than ~300 levels (airports, airlines, states). For anything larger, use a numeric form, frequency encoding, or out-of-fold target encoding.

5. **`Year` and the 2021 regime.**
   - It notes that trees can't extrapolate `Year`, but doesn't say what follows: 2021 rows go down the 2019 branches, so any 2018-versus-2019 effect is applied blindly.
   - Flag `Year` for the selection stage as a likely drop candidate.

6. **The pipeline must be one function applied to all three splits.**
   - Fit mappings on the training rows, then `transform(val)` and `transform(test)`.
   - LightGBM also remaps pandas categories at prediction time, but setting explicit training vocabularies (as its snippet does) is still good practice.

---

## 4. Merged final recommendation

| # | Transformation | Learned from train? | Expected test F1 vs 0.3567 |
|---|---|---|---|
| 1 | Replace `CRSDepTime` / `CRSArrTime` with numeric `dep_minute` / `arr_minute` (correct HHMM parsing, 2400 → 0 plus a carry flag). Don't add hour; `*TimeBlk` already provides it. | No | **Up**, ~+0.003 to +0.010 |
| 2 | Aircraft rotation features from `Tail_Number`: leg number of the day, scheduled ground time since the previous in-scope leg, legs per day (NaN when the chain breaks). Add tail frequency; let feature selection decide on raw tail identity. | Frequency only | **Up (uncertain)**, ~0 to +0.015 |
| 3 | Directed `route` categorical (~1–2k levels; consider out-of-fold target encoding or frequency instead of native if it overfits) and `is_regional_operated`. | Only if encoded | **Same/up**, ~0 to +0.005 |
| 4 | Fix `dest_snow_unknown` to nullable 0/1; keep all weather NaNs; add wind u/v components, `tmin <= 0` × `prcp`, and `tmax − tmin` for both airports. | No | **Same/slightly up**, ~0 to +0.004 |
| 5 | Holiday distance features (Thanksgiving, Christmas, July 4, Labor Day, using observed dates). Skip `day_of_year`. | No | **Same/slightly up**, ~0 to +0.003 |
| 6 | Keep flight numbers **numeric**; don't convert to 7k-level categoricals. Optionally add a frequency encoding of airline + flight. Leave duplicated ID columns to feature selection. | Frequency only | **Same** (avoids a likely **down**) |
| 7 | Experiment last: out-of-fold (date-grouped), smoothed target encoding for route and airline-route, plus training-fitted origin × hour × weekday demand counts. | **Yes** | **Uncertain/possibly down** (2021 shift), −0.008 to +0.005 |
| — | Throughout: evaluate on validation (F1 **and** PR-AUC); bootstrap test F1 confidence intervals; treat changes under ~0.003 as noise; record the daily-weather timing caveat as a limitation. | — | — |

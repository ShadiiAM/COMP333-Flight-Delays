# Decisions: human judgment at each stage

For each point: what the two LLMs said, what we measured, and **the decision and why**.

Scores: validation F1 / test F1 (delayed class). The rule was to decide on **validation**. Test scores were visible at the same time (see `results/verification.md`, section 4). All runs: `results/experiments.csv`.

Noise level: test-row bootstrap CI ≈ ±0.001; model-to-model noise (training randomness, threshold) is larger, measured with seeds in `results/verification.md`. Differences below ≈0.003 are treated as no difference.

---

## Stage 00: data discovery

**D00-1. Flight source.** Both LLMs: official BTS, not a Kaggle copy. Measured: training on data filtered like the Kaggle copy (no flights 1-14 min late) → test F1 0.3601 → 0.3577 (−0.0024).
**Decision:** keep the official BTS data as the flight source. **Why:** BTS is the source that defines `ArrDel15`. Our Phase 1 record linkage showed the Kaggle copy silently drops every cancelled flight and every flight 1-14 min late, which shifts the label distribution. Training on such data measurably costs F1 (−0.0024), so there is no reason to use it.

**D00-2. Weather source.** Both LLMs: NOAA GSOD, which has airport stations with pressure and wind everywhere, instead of Meteostat (city stations) + GHCN.
**Decision:** keep Meteostat + GHCN; report GSOD as the main limitation and next step. **Why:** We agree GSOD would be the better weather source: airport stations everywhere, with pressure and wind, which would also remove our 15-city limit. But re-collecting and re-integrating a new weather source is not feasible before the deadline. Our two sources already cover every scoped airport, so we report it as the main limitation and the first next step.

**D00-3. Same-day weather is not strictly "known before departure"** (both LLMs; Codex insists, Claude calls it acceptable if stated). Measured: previous-day weather instead → validation 0.3354 → 0.3083, test 0.3601 → 0.3578, AUC −0.013.
**Decision:** keep same-day weather, state the perfect-forecast assumption, report the previous-day result. **Why:** The task is defined with "the day's weather", and a strictly pre-departure design would need archived forecasts, which none of our sources provide. So we keep same-day weather but call it what it is, a perfect-forecast assumption, and show its cost: previous-day weather loses 0.027 validation F1 and 0.013 test AUC.

## Stage 01: integration

**D01-1. Weather for every destination airport, not only the 18 scoped ones** (both LLMs). Flights with destination weather 18.6 % → 99.5 %. Measured: validation 0.3354 → **0.3486**, test 0.3601 → **0.3674**, AUC 0.667 → 0.677.
**Decision:** adopt. **Why:** It is the largest validation gain of the whole project (+0.013 F1, +0.009 AUC). It uses data we already had, since GHCN has stations at 294 of the 296 airports. It applies exactly the same station-matching logic as for the origin airports, so it adds no new leakage risk.

**D01-2. Destination weather on the local arrival date** (both LLMs). Claude's "arrival clock < departure clock" rule puts 27,155 flights on the wrong day (Codex's critique was right); the exact rule recovers the time-zone shift from the schedule. Measured (exact rule): validation 0.3349, test 0.3525 (vs 0.3354 / 0.3601).
**Decision:** keep destination weather on the departure date; keep the exact arrival-date rule in the code. **Why:** On validation the arrival-date join is no better (0.3349 vs 0.3354), and it changes the date for only 2.7 % of flights. We keep the exact rule in the code as the correct version, because Codex's critique showed Claude's simpler rule misdates 27,155 flights, and we report that catch.

**D01-3. State for Meteostat matching** (Claude: "use the `*State` column"). That would give DCA and IAD the state VA, so they would lose Washington's Meteostat weather. Measured: validation 0.3349, test 0.3580.
**Decision:** reject; take the state from the city name ("Washington, DC"). **Why:** The airport's state column says VA for DCA and IAD, while the city they serve, and Meteostat's station, is Washington, DC. Following Claude's suggestion would silently remove wind, pressure and snow data for two of our 18 airports, and it measured worse on validation.

**D01-4. Meteostat by nearest city centroid within 50 km (Codex) vs (city, state) name match (ours).** Identical stations for all 18 airports.
**Decision:** keep the (city, state) name match. **Why:** Codex's spatial rule and our (city, state) name match pick exactly the same station for all 18 airports. The agreement validates our match, and the name match is simpler to explain and audit.

**D01-5. Station distance cap** (Claude 10/25 km, Codex 50 km). Among the 18 departure airports, only AZA (35 km) is affected.
**Decision:** no distance cap. **Why:** A cap would only affect AZA (35 km from its station), which then falls back to the Phoenix Meteostat station anyway. The cap would remove information without fixing a real mismatch.

> **Correction (final review):** this was checked only for the 18 departure airports. Once D01-1 added weather for every destination, 23 destinations were more than 40 km from their station, and five island airports more than 1,600 km. Both LLMs were right to ask for a limit. See `results/verification.md`, section 7.

## Stage 02a: cleaning

Measured at the cleaning stage, on the Phase 1 rules (validation 0.3317 / test 0.3567).

| Variant (who suggested it) | Validation F1 | Test F1 |
|---|---|---|
| Phase 1 cleaning rules | 0.3317 | 0.3567 |
| Snow depth left NaN, no zero fill (Codex) | 0.3338 | 0.3554 |
| Wind/pressure gaps left NaN (Codex) | 0.3318 | 0.3543 |
| No weather imputation at all (Codex) | 0.3326 | 0.3524 |
| Monthly fill values from training years only (Codex: no 2020-21 information) | 0.3313 | 0.3516 |
| + Meteostat date alignment (Denver is shifted by one day) + diurnal check (SMF 53.9 °C) | 0.3295 | 0.3518 |
| Both sources kept separate (no fusion; Codex) | 0.3310 | 0.3521 |
| Keep the time-inconsistent training rows (131 with a label) (Codex) | 0.3314 | 0.3432 |
| Invalid durations → NaN instead of the route median (both) | 0.3318 | 0.3567 |

**D02a-1. Imputation (snow/wind/pressure) vs NaN.** Codex says keep NaN for LightGBM. Validation is equal (within noise); test favours imputation.
**Decision:** keep the imputation, with the "snow unknown" flag. **Why:** Leaving the gaps as NaN (Codex) is no better on validation and worse on test in every variant. The "snow unknown" flag already tells the model where a zero was imputed, so imputing does not hide the missingness.

**D02a-2. Climatology from training years only.** Leak-free; test drops 0.005, validation unchanged.
**Decision:** adopt (training years only). **Why:** Fill values computed over 2018-2021 put test-period weather statistics into the training features. That is leakage, whatever it does to the score. A slightly lower but honest test number is the one we want to report.

**D02a-3. Meteostat date alignment + diurnal check.** Found by running the lag test Claude proposed in stage 01, and from Claude's critique of Codex (53.9 °C is impossible for Sacramento in March).
**Decision:** leave out; document the finding and its measured effect (on the final path: validation F1 0.3436 → 0.3423, AUC 0.6735 → 0.6727). **Why:** The fixes are correct, and we document both data errors (Denver's one-day shift, the 53.9 °C reading). But the decision rule is validation, and validation was slightly lower on every metric, so including them would contradict the protocol we apply everywhere else.

**D02a-4. Dropping `Tail_Number`, `Year`, IDs** (Claude wanted this at cleaning).
**Decision:** keep these columns through cleaning; decide on them in feature selection. **Why:** `Tail_Number`, `Year` and the IDs contain valid values, so there is nothing to clean. Whether they make good features is a feature-selection question, and stage 02c measured it.

## Stage 03: modelling (threshold rule)

**D03-1. Decision threshold under the change in delay rate** (validation 13.6 % vs training 18.2 %). Both LLMs: tune on validation reweighted to a delay rate fixed in advance; never use the test rate. The code-allowed LLM runs tuned on the same months of 2019 instead.
**Decision:** reweight validation to the training rate, 18.2 %. **Why:** The validation period (Jan-Jun 2021, 13.6 % delayed) was unusually quiet, so a threshold tuned on it under-flags in a normal period. Reweighting validation to the 2018-19 rate uses a delay rate taken from training data, not from test. Both LLMs recommended it. The code-allowed LLM runs then showed on test flights that our old threshold flagged too few delays, which is when we adopted it.

## Stage 02b: transformation

**D02b-1. Which LLM transformations to add.** Measured one by one (see `prompts/02b_transformation/README.md`): congestion counts are the clear winner (validation F1 +0.0035, best AUC); holidays and weather interactions help slightly; route and minutes-since-midnight do not help alone. On the final path, all six together: validation F1 0.3436 → 0.3489, AUC 0.6735 → 0.6782.
**Decision:** all six as candidates. **Why:** Transformation creates candidate features; feature selection decides which to keep. Each new feature was checked for leakage: the congestion counts include cancellations, and the climatology is training-only. Feature selection then picked the useful ones on validation.

**D02b-2. Aircraft rotation features** (Claude's top idea): not built, because our data has only departures from the 18 airports (most inbound legs are missing) and the tail number recorded is the aircraft that actually flew (Codex's availability objection).
**Decision:** do not build aircraft-rotation features. **Why:** Our data only contains flights departing the 18 airports, so most inbound legs of an aircraft are missing and rotation features cannot be computed reliably. The recorded tail number is also the aircraft that actually flew, which can change on the day: a leakage risk Codex pointed out.

## Stage 02c: feature selection

| List (proposed by) | Features | Validation F1 | Validation PR-AUC | Test F1 | Test AUC |
|---|---|---|---|---|---|
| All candidates after transformation | 82 | 0.3489 | 0.2991 | 0.3672 | 0.6782 |
| Phase 1 hand-picked list | 30 | 0.3486 | 0.2908 | 0.3626 | 0.6766 |
| Claude list A | 31 | 0.3574 | 0.3104 | **0.3781** | **0.6856** |
| Codex list | 35 | **0.3614** | **0.3140** | 0.3711 | 0.6855 |

**D02c-1. Final feature list.** Codex's list is best on every validation metric; Claude's would have scored higher on test.
**Decision:** Codex's 35 features, chosen on validation as the protocol requires. **Why:** Codex's list is best on every validation metric. Claude's list scored higher on test, but switching to it because of that would turn the test set into a selection criterion and make the reported score optimistic. We report the difference instead.

## Stage 03: modelling (variants)

| Variant (suggested by) | Validation F1 (D03-1 rule) | Validation PR-AUC | Test F1 | Test AUC |
|---|---|---|---|---|
| Final model (seed 0) | **0.4151** | 0.3140 | 0.3877 | 0.6855 |
| Seeds 1 / 2 (noise check) | 0.4136 / 0.4129 | 0.3152 / 0.3129 | 0.3922 / 0.3929 | 0.6857 / 0.6862 |
| Positive-class weight 2 (Codex) | 0.4130 | 0.3133 | 0.3920 | 0.6842 |
| Learning rate 0.03, 1,490 trees (Claude) | 0.4150 | 0.3155 | 0.3878 | 0.6874 |
| Refit on train + Jan-Jun 2021 (Claude's top idea) | cannot be validated | n/a | 0.3957 | 0.6958 |

**D03-2. Class weight 2 and learning rate 0.03.** Neither beats the final model on validation by more than the seed spread (0.4129-0.4151). Learning rate 0.03 also takes 3x longer to train.
**Decision:** reject both; keep the final model. **Why:** Neither change beats the final model on validation by more than the seed-to-seed spread (0.4129-0.4151). We keep the simpler model; learning rate 0.03 would also triple the training time in Colab.

**D03-3. Refit on train + validation.** It scores higher on test (+0.008 F1, +0.010 AUC), which supports Claude's diagnosis that 2019→2021 drift is the main loss. But once validation becomes training data, nothing is left to choose it on.
**Decision:** keep the validation-chosen final model; report the refit as a sensitivity result. **Why:** Once validation is part of training, nothing is left to choose the refit on, and adopting it after seeing its test score would be selection on test. Its +0.010 AUC is still valuable evidence that drift from 2019 to 2021 is the main limitation. We report it as the most promising next step.

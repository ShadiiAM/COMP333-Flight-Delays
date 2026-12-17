# Verification: how we know the final numbers can be trusted

The brief asks (section 4) for the process used to verify the final results, plus a dataset-awareness check for each LLM. The awareness check is in [`awareness_check.md`](awareness_check.md). This file covers the rest.

## 1. The data is what we think it is
- **16 automated checks** run at every database build (`scripts/build_db.py`), all passing on the rebuild for this phase. They cover: 48 months loaded; unique flight keys; 18 airports each with a GHCN station ≤ 40 km; 26,298 weather rows = 18 × 1,461; label = BTS `ArrDel15` (0 mismatches); Kaggle rows found in BTS; time arithmetic; delayed share 16.3 %; and more.
- **Byte-identical rebuild:** the raw files on the new machine match the Phase 1 statistics to the byte, and `report/stats/dataset_stats.csv` came out identical.
- **The SQL and pandas pipelines agree:** `tests/test_pipeline.py::test_phase1_rules_reproduce_the_sql_feature_table`. The pandas pipeline with the Phase 1 rules reproduces the SQL feature table exactly: **5,001,774 flights (train + validation + test), all 30 features and every label**, at 32-bit precision (the precision the model trains on).

## 2. Every stage is scored on the same flights
- **Fixed evaluation set:** validation (635,323 flights) and test (821,188) are frozen in `eval_ids.parquet`, with their labels. Cleaning may drop or relabel **training** rows only.
- **Tested:** `test_every_stage_is_scored_on_the_same_flights_and_labels` builds the raw and prepared frames and checks the ids and labels match. `run_stage_experiments.py --table` also asserts identical test labels before computing each delta.

## 3. No leakage
- **Allowlist, not a drop list.** Only 43 schedule/identity columns known before departure enter the data at all (`scripts/export_colab_data.py`). We excluded `Originally_Scheduled_Code_Share_Airline`: it is filled for 593 flights, **45 % of them delayed** (vs 16 %), because it records a carrier swap after the fact.
- **Univariate probe** (`scripts/leakage_probe.py`, [`leakage_probe.csv`](leakage_probe.csv)): no baseline input column separates delayed flights with ROC-AUC above **0.61**. The positive control `DepDelay` reaches **0.92**.
- **Leakage demo:** adding `DepDelay` to the final features gives test F1 **0.81** (AUC 0.94) instead of ~0.36. A leak would be impossible to miss.
- **No statistics from the evaluation period:**
  - categories, climatology fill values (decision D02a-2, found by Codex), temperature anomalies and Meteostat date alignment are all computed on **2018-2019 only**;
  - congestion counts use the published schedule, cancellations included (Claude's condition, checked);
  - the threshold is chosen on validation, with a delay rate fixed in advance (D03-1), never the test rate.
- **Stated assumption, measured:** same-day weather is a *perfect forecast*, because a daily total includes hours after departure (both LLMs). Using the previous day's weather instead costs 0.027 validation F1 and 0.013 test AUC (`final_weather_lag1`).

## 4. Are the differences real?
- **Paired bootstrap:** every delta in the improvement table has a 95 % CI from a paired bootstrap over the 821,188 test flights.
- **Training noise:** that bootstrap does not capture randomness from training or from the threshold, so the final model was retrained with three seeds. Final model with seeds 0 / 1 / 2: test F1 **0.3877 / 0.3922 / 0.3929** (mean 0.391), AUC 0.6855-0.6862. The reported seed-0 number is the lowest of the three. The baseline was trained with one seed only. Differences below ~0.005 F1 are treated as noise.
- **Threshold sensitivity:** F1 at a validation-tuned threshold is sensitive because validation is a quieter period (13.6 % delayed vs 19.4 % in test). Example: keeping 131 extra training rows out of 3.5 M moved test F1 by 0.013 while validation F1 and AUC stayed the same. We therefore also report threshold-free scores (ROC-AUC, validation PR-AUC) and fixed the threshold rule in stage 03 ([`threshold_rules.csv`](threshold_rules.csv)).
- **How decisions were made, and the limit of that:** our rule was to decide on validation scores, and we kept to it when test pointed the other way (the feature list, the refit). But test scores were shown next to the validation scores when we decided, so the test set was not fully blind.
- **The threshold rule (D03-1) is the weakest case.** Both LLMs recommended it before we saw any test effect, and its 18.2 % rate comes from training data. But we adopted it after seeing on test flights that our old threshold flagged too few delays. Validation cannot rank threshold rules, so treat the absolute F1 of 0.3877 as slightly optimistic. ROC-AUC does not depend on the threshold.
- **Like-for-like comparison:** the rule also lifts the baseline (0.3647 → 0.3844). The improvement table therefore uses the same rule for the baseline and each step. On that basis, data preparation adds +0.0064 F1 (old rule) or +0.0033 F1 (final rule). Under the final rule, cleaning alone scores slightly below the baseline (−0.0035).

- **Shuffled-label check (Codex):** with training labels randomly permuted, the same pipeline collapses to test AUC **0.4997** and F1 0.3250. That is exactly the "always delayed" score, so the model learns real signal, not an artifact of the pipeline.

## 5. The Colab notebook reproduces the local results
`notebooks/final_pipeline.ipynb` is generated from the tested source files (`scripts/build_colab_notebook.py` inlines `pipeline.py` and `evaluation.py` verbatim), and `test_committed_notebook_matches_the_source_code` fails if the two differ. LightGBM runs with `deterministic=True`. **Local run (2026-12-17):** every cell after the download cell was run in order on the full data, without errors. All predictions for the 635,323 validation and 821,188 test flights, at all four stages, are **identical** to the saved predictions behind `results/`: baseline 0.3647, cleaning 0.3681, transformation 0.3672, feature selection 0.3711, final model 0.3877. The download cell was tested separately against the public release, including the SHA-256 check. An earlier version needed about 13 GB of memory and crashed on free Colab; this one peaks at about 7 GB. 

**Colab run (2026-12-17):** the [shared notebook](https://colab.research.google.com/drive/1Y_FScNUuCjwWv-_d_XMz4GtAmX4zKkjj?usp=sharing) ran from top to bottom on a free Colab runtime without errors, using the same code as this repository. Every F1, ROC-AUC, confidence interval and tree count it prints matches the local run. Training took about 33 minutes in total and memory peaked at 6.0 GB. The copy in `notebooks/` contains those outputs.

## 6. LLM claims were checked before acting on them
Every LLM claim we acted on was checked against the data (details in each stage README). Examples:

| Claim | Who | Check | Verdict |
|---|---|---|---|
| GHCN values are tenths of °C / mm | Claude (Codex: unverified) | Sample rows; source agreement after ÷10 (0.00 °C at 4 airports) | correct |
| Match Meteostat on (city, state); take the state from `*State` | Claude | `integrate(state_from="airport_state")` | first half correct; second loses DCA/IAD weather |
| Arrival date = next day if arrival clock < departure clock | Claude | Exact rule from the schedule | wrong for 27,155 flights (Codex's critique) |
| The two weather sources may not be independent; lag test | Codex / Claude | Lag −1/0/+1 MAE | identical at 4 airports; Denver shifted by one day |
| 53.9 °C TMAX is an error | Claude (critique) | Station-day lookup | Sacramento, 19 Mar 2018: real error |
| Fill statistics must come from training years only | Codex | Code review of the Phase 1 rule | real leak, fixed |
| Congestion counts leak if cancellations are excluded | Claude | Code: counts include every scheduled row | no leak |
| `dest_freezing_precip` encodes "unknown" as 0 | Claude (FS stage) | Null share 0 % vs 81 % | real bug in our code, fixed |
| Tail number missingness is a cancellation proxy | Claude (critique) | Nulls in training rows: 0 % | not applicable to our training rows |

## 7. Known data limitation: distant weather stations
Every destination is matched to its **nearest** GHCN station, with no distance limit. For most airports that station is at the airport. But 23 destinations (1.1 % of test flights) use a station more than 40 km away. Five of them are island airports whose station is more than 1,600 km away: San Juan, St. Thomas, St. Croix, Guam and Pago Pago (0.4 % of test flights). Their destination temperature and precipitation are therefore wrong. Two airports, PBI and ISN, have no coordinates in our airport file and get no destination weather. We found this in a final code review. Both LLMs had recommended a distance limit (decision D01-5).

## 8. Automated tests
`uv run --no-sync pytest`. There are 24 pipeline tests:
- **19 run on any clone.** They cover: F1, bootstrap and threshold maths; rounding; the arrival-date rule; the export allowlist; training-years-only fill values and temperature anomalies; unknown weather staying unknown; holidays; congestion counts; weather joined to the right airport and day; unseen categories; rejection of misspelt options and leaked columns; the notebook matching the source; and recovery from a damaged download.
- **5 need the data** in `data/` and are skipped without it: no post-departure column in the extract or the features, integration matching Phase 1, the same evaluation flights in every stage, and SQL parity. SQL parity covers the Phase 1 rules; the final configuration has no SQL twin.

The 4 Phase 1 app-model tests also run on any clone.

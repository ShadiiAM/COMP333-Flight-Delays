# Stage 04: testing and verification

**Files:**
- `prompt.md`: describes the whole pipeline and the reported results.
- `{claude,codex}/response.md`: the answers; cross-critiques; raw logs (0 tool calls).

## What we asked
Which automated tests to write (data, unit, parity, model), and how to:
- prove there is no leakage, from post-departure columns or from the evaluation period;
- check that improvements of 0.003-0.01 F1 are real;
- verify that the Colab notebook reproduces the local results;
- verify claims made by an LLM.

Plus a checklist for a sceptical grader.

## What the LLMs recommended

| Area | Claude | Codex |
|---|---|---|
| Leakage, columns | Feature provenance table; forbidden-column test on the saved model; grep the code; **single-feature AUC scan** | **Feature allowlist**; fit provenance (training ids only); suspicious-feature check |
| Leakage, period | Selection and threshold on train/validation only; historical features from training years only; "test F1 ≫ validation F1" is a red flag | Same; fitted statistics from training data only |
| Parity | SQL vs pandas on ids, labels and every feature; Colab: same code, pinned versions, **manifest of input hashes**, compare artifacts | SQL vs pandas, including intermediate stages; training vs app features; batch-boundary invariance |
| Model | Reproducibility, threshold recomputed in the test | **Shuffled-label check**; hand-built confusion matrix for F1; probability validity; sanity baselines |
| Small deltas | Paired bootstrap on the same test rows; repeated seeds | Paired comparisons; don't over-read single splits |
| LLM claims | Run the query yourself and log it; accept methodological advice only if it passes the leakage tests and improves validation | Treat claims as hypotheses; verify against data and documentation |

## How we validated it / what we built
We implemented the overlapping core plus one distinctive check from each LLM:

| Check | Source | Where | Result |
|---|---|---|---|
| Pre-departure **allowlist** (43 columns) | Codex | `scripts/export_colab_data.py`; `test_export_allowlist_has_no_post_departure_column` | passes; `Originally_Scheduled_*` excluded as a leak (45 % delayed vs 16 %) |
| **Single-feature AUC scan** | Claude | `scripts/leakage_probe.py`, `results/leakage_probe.csv` | max 0.61 on real inputs; positive control `DepDelay` 0.92 |
| Leakage demo (add `DepDelay`) | (ours) | experiment `leak_depdelay` | test F1 0.81: a leak is impossible to miss |
| **SQL vs pandas parity** | both | `test_phase1_rules_reproduce_the_sql_feature_table` | 5,001,774 rows, 30 features, all labels identical |
| Same evaluation flights in every stage | both | `test_every_stage_is_scored_on_the_same_flights_and_labels` | passes |
| F1 / bootstrap maths, threshold tuning, rounding, time-zone rule | Codex (hand-built cases) | `tests/test_pipeline.py` unit tests | pass |
| **Input manifest (SHA-256)** for Colab | Claude | `data/colab_manifest.csv`, checked in the notebook | passes on the published release |
| **Shuffled-label check** | Codex | experiment `test_shuffled_labels` | test AUC 0.4997, F1 0.3250 (= always "delayed"): passes |
| Seeds | both | experiments `final_model_seed*` | test F1 0.3877 / 0.3922 / 0.3929; AUC 0.6855-0.6862 |
| Paired bootstrap CIs | both | `run_stage_experiments.py --table` | in the improvement table |

**Cross-critique.**
- **Codex on Claude:** some of its tests assert dependencies that are not guaranteed.
- **Claude on Codex:** generic coverage, with no priority on what would actually break here.

## What we changed, and why (human judgment)
- **Implemented:** the tests that guard the numbers we report (leakage, parity, fixed evaluation set, noise).
- **Not implemented:** test suites for things we do not ship. Examples: batch-boundary invariance (no batching), DST unit tests (the exact arrival rule is tested on hand cases), app parity (the Phase 1 app tests already cover it).

## Measured effect
Verification results are collected in `results/verification.md`.

## Two-LLM comparison
- **Agreement:** on the essentials (allowlist, parity, training-only statistics, paired bootstrap).
- **Claude:** project-specific, e.g. the "test F1 ≫ validation F1 is a red flag" rule.
- **Codex:** more exhaustive and generic.
- **Each contributed one check we would not otherwise have:** the hash manifest from Claude, shuffled labels from Codex.

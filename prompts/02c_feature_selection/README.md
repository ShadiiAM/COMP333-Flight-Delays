# Stage 02c: feature selection

**Files:**
- `prompt.md`, plus `context.md`: the 82 candidate columns with type, cardinality, nulls and examples.
- `{claude,codex}/response.md`: the answers; cross-critiques; raw logs (0 tool calls).

## What we asked
Which selection method to use (filter, embedded or wrapper, at ~3 min per fit), and which columns to drop and why. Then a concrete final list, how to validate it without touching test, how to check stability between 2018-19 and 2021, and a predicted F1.

The prompt gave:
- the scores so far;
- the functional dependencies found in Phase 1 (`Origin` → all origin IDs and names; marketing code = IATA code → DOT ID; `Month` → `Quarter`; `CRSDepTime` → `DepTimeBlk`; …);
- the fact that `Year` takes only 2018/2019 in training and only 2021 in evaluation.

## What the LLMs recommended

| | Claude | Codex |
|---|---|---|
| Method | Rule-based pruning (FDs, transfer, cardinality, leakage), then a few wrapper comparisons on validation, inner temporal split, adversarial validation for drift | Rule-based pruning first, then grouped wrapper tests on chronological folds; treat SHAP as diagnostic only |
| Drop | All FD duplicates; `Year`; `Tail_Number`, flight numbers, raw IDs; `day_of_month`; `season`; near-empty columns | All FD duplicates; `Year`; `Tail_Number`, flight numbers, raw IDs; route, derived summaries |
| Keep | Calendar, minutes, duration, distance, both carriers, airports, **congestion**, origin + destination weather, freezing flags, anomaly, worst-of maxima | Calendar **incl. `day_of_month`, `day_of_year`**, both carriers + code-share partner, airports, minutes, congestion, 9 weather variables per airport incl. wind direction and the snow-unknown flag |
| Final list | **List A: 31 features** | **35 features** |
| Leakage notes | Congestion is valid only if cancellations are counted; anomaly only if its climatology is training-only; **`dest_freezing_precip` shows 0 % nulls although destination weather is 81 % missing: a bug** | Weather timing again; check availability of the traffic counts |
| Predicted test F1 | ≈ 0.36-0.37 (≈ the 69-feature result) | no single number |

**Cross-critique.**
- **Codex on Claude:** "deterministic does not mean useless to a finite tree"; several drops are hypotheses, not findings; shift diagnostics over-interpreted.
- **Claude on Codex:** keeping `day_of_year` and `day_of_month` with two training years invites date memorisation; `Operated_or_Branded_Code_Share_Partners` is near-redundant; its fold plan exceeds the fit budget.

## How we validated it
- **Claude's bug report was correct.** Comparing NaN gave False, so "unknown" was encoded as 0. We fixed it in `transform()`: the flag is NaN where its inputs are missing.
- **The two leakage conditions were checked and hold:** `schedule_load` counts every scheduled flight including cancellations, and the anomaly climatology uses 2018-19 rows only.
- **The candidate lists were trained with identical settings and compared on validation.** Test was reported, not used.

## What we changed, and why (human judgment)
- **D02c-1:** **Codex's 35-feature list.** It is the best on every validation metric (F1, PR-AUC and reweighted F1). Claude's list A would have scored higher on the test set. We did **not** switch: choosing on test would make the reported test score optimistic. This is exactly the situation the validation/test split exists for.
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect
Final path: all-destination weather, decided cleaning, all six transformations.

| List (proposed by) | Features | Validation F1 | Validation PR-AUC | Test F1 | Test ROC-AUC | Test F1, threshold rule D03-1 |
|---|---|---|---|---|---|---|
| All candidates after transformation | 82 | 0.3489 | 0.2991 | 0.3672 | 0.6782 | 0.3863 |
| Phase 1 hand-picked list | 30 | 0.3486 | 0.2908 | 0.3626 | 0.6766 | 0.3782 |
| Claude list A | 31 | 0.3574 | 0.3104 | **0.3781** | **0.6856** | **0.3926** |
| **Codex list (chosen)** | 35 | **0.3614** | **0.3140** | 0.3711 | 0.6855 | 0.3877 |

Feature selection is the largest single preparation gain on validation (+0.0125 F1, +0.015 PR-AUC over all candidates). Both LLM lists beat the Phase 1 list, which lacked the congestion and holiday features and the operating carrier.

## Two-LLM comparison
- **They agreed on about 25 of the features:** the FD drops, the ID and `Tail_Number` drops, congestion and weather.
- **They differed on calendar granularity** (`day_of_month`, `day_of_year`) and a few weather extras. Codex's extra calendar detail helped on validation, despite Claude's memorisation warning.
- **Claude contributed the most valuable single item of the stage:** it found a real bug in our code.
- **Working with both helped:** without Claude's list there would be no evidence that the choice matters on test; without Codex's we would have shipped a list that is worse on validation.

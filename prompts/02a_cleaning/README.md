# Stage 02a: data cleaning

**Files:**
- `prompt.md`, plus `context.md`: real data-quality facts from `scripts/prompt_context.py`.
- `{claude,codex}/response.md`: the answers; cross-critiques; raw logs (0 tool calls).

## What we asked
Which cleaning steps, in what order, on the integrated raw table:
- missing weather per source and variable (LightGBM handles NaN natively);
- the 184 completed flights with contradictory time columns (all years; 136 of them in the training years), the 75 with a missing `ArrDelay`, and extreme delays;
- how to combine the two weather sources;
- which columns to drop;
- leakage pitfalls;
- the predicted F1 effect of each step.

The prompt gave the baseline score (test F1 0.3539) and the fixed evaluation protocol, but not our Phase 1 rules.

## What the LLMs recommended

| Question | Phase 1 rule | Claude | Codex |
|---|---|---|---|
| GHCN units | ÷10 | ÷10 (evidence: max 539 = 53.9 °C) | ÷10 "as specified", verify |
| Combining sources | GHCN first, Meteostat fallback | same | keep both, test fusion as an experiment |
| Missing snow depth | 0 + "unknown" flag (0 on warm days) | structural zeros | **keep NaN**: missing is not zero |
| Wind/pressure gaps | interpolate ≤ 3 days, else airport-month mean | (not emphasised) | **keep NaN**; any learned fill must use **training years only** |
| `CRSElapsedTime` ≤ 0 (5 flights) | route median | NaN | NaN |
| 184 inconsistent training rows | drop | drop | audit; don't drop automatically |
| `Tail_Number`, `Year`, IDs | (feature selection) | drop at cleaning | ablation, not cleaning |
| Same-day weather | used | fine if stated | **priority 1: replace** |
| Predicted effect | | test F1 0.354-0.365; "> +0.01 means a leak" | mostly ≈ 0, one material unknown |

**Cross-critique.**
- **Claude on Codex:** the GHCN TMAX of **53.9 °C** "is an error", because Phoenix's record is about 50 °C and Meteostat's maximum is 47.8 °C. Also: filling 0 snow is right for Honolulu.
- **Codex on Claude:** zero snow fill isn't supported by station metadata; the "accepted forecast approximation" violates the task; the HHMM parser accepts 2401-2459.

## How we validated it
- **The 53.9 °C value:** it is **Sacramento, 19 Mar 2018**, with a minimum of 1.7 °C that day while Meteostat says 18.9 °C. A real error that the Phase 1 range filter (−60..60 °C) let through. *Claude right.*
- **Source fusion:** at ATL, BOS, PHX and HNL the two sources agree to 0.00 °C, i.e. Meteostat re-publishes GHCN. Denver's Meteostat record is shifted by one day (lag test from stage 01). We added two new steps: `meteostat_align_dates` (lag chosen per airport on training years) and `weather_diurnal_check` (TMAX − TMIN > 35 °C → missing).
- **Training-years climatology:** Phase 1 averaged its fill values over 2018-**2021**, so test-period weather statistics entered the training features. *Codex right.* Fixed with `climatology_from_train_years`.
- **Each suggestion measured as a switch** of `clean_weather` / `clean_flights` (below).

## What we changed, and why (human judgment)
- **D02a-1:** kept the Phase 1 imputation; the "snow unknown" flag preserves missingness for the model. The NaN variants are no better on validation and are worse on test.
- **D02a-2:** **adopted training-years-only fill values**, although test F1 drops. A lower but leak-free number is the honest one.
- **D02a-3:** Meteostat alignment + diurnal check: **left out, documented.** They fix real errors, but validation was slightly lower on every metric. On the final path: validation F1 0.3436 → 0.3423, AUC 0.6735 → 0.6727.
- **D02a-4:** dropping IDs and `Tail_Number` moved to feature selection: they are valid values, only poor features.
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect
Cleaning stage, Phase 1 integration, all candidate columns. Reference: baseline 0.3328 / 0.3539.

| Variant (suggested by) | Validation F1 | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Phase 1 cleaning rules | 0.3317 | 0.3567 | 0.6657 |
| Snow depth left NaN (Codex) | 0.3338 | 0.3554 | 0.6646 |
| Wind/pressure gaps left NaN (Codex) | 0.3318 | 0.3543 | 0.6651 |
| No weather imputation at all (Codex) | 0.3326 | 0.3524 | 0.6653 |
| Fill values from training years only (Codex) | 0.3313 | 0.3516 | 0.6644 |
| Both sources kept separate, no fusion (Codex) | 0.3310 | 0.3521 | 0.6646 |
| Keep the inconsistent training rows (131 with a label) (Codex) | 0.3314 | 0.3432 | 0.6641 |
| Invalid durations → NaN (both) | 0.3318 | 0.3567 | 0.6657 |
| + Meteostat date alignment + diurnal check (new) | 0.3295 | 0.3518 | 0.6638 |

**Reading the table.** All validation scores lie within 0.003 of the Phase 1 rules: no cleaning choice changes the model materially, as both LLMs predicted ("≈ 0" for most steps). Test F1 moves more (0.343-0.357) because the threshold, chosen on a quieter validation period, is sensitive. ROC-AUC (threshold-free) is flat. Keeping 131 rows out of 3.5 M cannot really cost 0.013 F1; that is threshold noise. This is why the final comparisons also report AUC and seed-to-seed spread (`results/verification.md`), and why stage 03 fixes the threshold rule.

## Two-LLM comparison
- **Claude:** decisive and evidence-driven. Its critique found the 53.9 °C error. But it over-reached by dropping IDs at the cleaning stage, and called same-day weather a forecast.
- **Codex:** conservative ("keep NaN, audit, don't drop"). Its insistence on training-only statistics exposed a real leak in Phase 1.
- **Working with both helped:** each LLM's critique contributed one fix we adopted.

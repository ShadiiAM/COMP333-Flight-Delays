# Stage 03: modelling

**Files:**
- `prompt.md`: the prepared table, the current model, the delay rates per period.
- `{claude,codex}/response.md`: the answers; cross-critiques; raw logs (0 tool calls).

## What we asked
- Which model families and baselines to compare.
- How to handle the 18 % class imbalance for F1.
- How to tune within ~10-15 fits.
- **What to do about validation (13.6 % delayed) and test (19.4 %) having different delay rates.**
- Whether a random split or cross-validation is acceptable.
- What to report besides F1, and the single change most likely to improve test F1.

## What the LLMs recommended

| Topic | Claude | Codex |
|---|---|---|
| Models | Baselines (rate per airline × hour × month), logistic regression, LightGBM main, XGBoost/CatBoost optional | Same families; LightGBM main |
| Imbalance | Natural class balance + threshold tuning. Class weights change the threshold "in disguise". **No SMOTE** (interpolates categorical codes) | Same; try one moderate class weight (2); **no SMOTE** |
| Tuning | Few fits: leaves, min rows per leaf, learning rate 0.03 for the final fit | Small grid; inspect the F1-vs-threshold plateau |
| Different delay rates | The validation-tuned threshold is probably **too high** for test. Fix the deployment rate **in advance** (the training rate, 18.2 %) and reweight validation | Reweight validation to a delay rate chosen in advance; **never use the observed test rate**; season-aware checks |
| Split | Time split only; random split/CV leaks the future | Same |
| Single best change | **Refit on train + Jan-Jun 2021** before scoring test (drift is the main loss) | Season-aware threshold validation |
| Predicted test F1 | 0.37-0.39 | ~0.36-0.40 |

**Cross-critique.**
- **Claude on Codex:** the "single change" improves stability, not test F1; the historical folds don't measure what they claim; the fit budget doesn't add up.
- **Codex on Claude:** the refit loses a clean place to choose the threshold; some numerical claims are unsupported.

## How we validated it
- **Threshold rule:** `fit_eval(threshold_prior=…)` reweights validation to a fixed delay rate. `scripts/posthoc_threshold.py` applied it to every saved run: the effect was consistent across all of them (test F1 +0.015 to +0.025), with no test information used.
- **The direct-prediction experiment** (`results/direct_prediction.md`) gave independent evidence. Both LLMs, writing their own LightGBM with code, tuned their threshold on Jul-Dec 2019 (the same season as test) and beat our original threshold on the same 2,000 flights.
- **Variants measured on the final features:** class weight 2 (Codex), learning rate 0.03 (Claude), refit on train + validation (Claude), and two extra seeds for noise.
- **SMOTE and random-split CV:** not run. Both LLMs advised against them for clear reasons, and they would cost budget.
- **Logistic regression and XGBoost:** compared in Phase 1 (`report/model/model_results.md`): LightGBM ≥ XGBoost > logistic regression.

## What we changed, and why (human judgment)
- **D03-1:** threshold tuned on validation reweighted to the 2018-19 delay rate (18.2 %).
- **D03-2:** rejected class weight 2 and learning rate 0.03: no validation gain beyond seed noise.
- **D03-3:** kept the validation-chosen model and reported the refit as a sensitivity result. Adopting it after seeing its test score would make the test score a selection criterion.
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect
Final features (Codex's 35). Test set: 821,188 flights.

| Variant (suggested by) | Validation F1 | Validation PR-AUC | Test F1 | Test AUC |
|---|---|---|---|---|
| Plain validation threshold (stage protocol) | 0.3614 | 0.3140 | 0.3711 | 0.6855 |
| **Threshold rule D03-1 = final model** (both) | 0.4151 (reweighted) | 0.3140 | **0.3877** | 0.6855 |
| Same model, seeds 1 / 2 | 0.4136 / 0.4129 | 0.3152 / 0.3129 | 0.3922 / 0.3929 | 0.6857 / 0.6862 |
| + positive-class weight 2 (Codex) | 0.4130 | 0.3133 | 0.3920 | 0.6842 |
| + learning rate 0.03 (Claude) | 0.4150 | 0.3155 | 0.3878 | 0.6874 |
| Refit on train + Jan-Jun 2021 (Claude) | n/a | n/a | 0.3957 | **0.6958** |
| Training labels shuffled (Codex's check) | 0.2399 | n/a | 0.3250 (= always "delayed") | 0.4997 |

**Reading it.**
- **The threshold rule is the largest modelling gain:** +0.017 test F1 at no cost to ranking (AUC unchanged). It lifts the raw-data baseline too (+0.020), so it is not evidence that data preparation helped. It was adopted after its effect on test flights was visible (see `results/verification.md`).
- **Class weighting only moves the threshold "in disguise",** as Claude predicted: same AUC, and no validation gain.
- **Seed noise is about ±0.003 F1 around the mean of 0.391,** so differences below ~0.005 are not meaningful.
- **The refit's AUC gain (+0.010) is real and larger than the noise.** Drift between 2019 and 2021 is the main limitation, and more recent training data is the most promising next step.

## Two-LLM comparison
- **They agreed on the essentials:** no SMOTE, time split, threshold tuning, and a prevalence correction with a prior fixed in advance. The correction turned out to be the largest modelling gain.
- **Claude's distinctive suggestion was the refit; Codex's was season-aware validation.** The code-allowed LLM runs effectively did the latter.

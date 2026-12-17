# Trained pipeline vs direct LLM prediction

Same 2000 test flights (random sample of Jul-Dec 2021, 382 delayed = 19.1%), same metric (F1 of the delayed class). The models use a threshold tuned on validation; the LLMs output 0/1 directly. CI: bootstrap over these flights (2,000 resamples); the last column is the paired difference to the final model.

| Predictor | F1 | 95% CI | Predicted delayed | Precision | Recall | ROC-AUC | F1 minus final model |
|---|---|---|---|---|---|---|---|
| Baseline model (raw data) | 0.361 | [0.315, 0.404] | 377 | 0.363 | 0.359 | 0.660 | -0.005 [-0.040, +0.028] |
| Baseline model, final threshold rule | 0.374 | [0.332, 0.414] | 506 | 0.328 | 0.435 | 0.660 | +0.008 [-0.024, +0.040] |
| Final pipeline model | 0.366 | [0.322, 0.406] | 466 | 0.333 | 0.406 | 0.663 | - |
| Always 'delayed' | 0.321 | [0.296, 0.344] | 2000 | 0.191 | 1.000 | nan | -0.045 [-0.086, -0.004] |
| Claude Opus 5.5, no code | 0.342 | [0.300, 0.378] | 543 | 0.291 | 0.414 | 0.637 | -0.024 [-0.063, +0.014] |
| Codex gpt-6.1-sol, no code | 0.341 | [0.306, 0.377] | 749 | 0.258 | 0.505 | 0.624 | -0.024 [-0.063, +0.016] |
| Claude Opus 5.5, no code, dates hidden | 0.342 | [0.304, 0.381] | 541 | 0.292 | 0.414 | 0.632 | -0.023 [-0.061, +0.014] |
| Codex gpt-6.1-sol, no code, dates hidden | 0.291 | [0.254, 0.328] | 648 | 0.231 | 0.393 | 0.581 | -0.074 [-0.116, -0.030] |
| Claude Opus 5.5, code allowed | 0.367 | [0.327, 0.407] | 490 | 0.327 | 0.419 | 0.653 | +0.001 [-0.035, +0.034] |
| Codex gpt-6.1-sol, code allowed | 0.376 | [0.337, 0.413] | 617 | 0.305 | 0.492 | 0.659 | +0.011 [-0.025, +0.046] |

## The first 500 flights alone (the original, smaller sample)

| Predictor | F1 (first 500) |
|---|---|
| Baseline model (raw data) | 0.389 |
| Baseline model, final threshold rule | 0.391 |
| Final pipeline model | 0.418 |
| Always 'delayed' | 0.379 |
| Claude Opus 5.5, no code | 0.412 |
| Codex gpt-6.1-sol, no code | 0.366 |
| Claude Opus 5.5, no code, dates hidden | 0.443 |
| Codex gpt-6.1-sol, no code, dates hidden | 0.320 |
| Claude Opus 5.5, code allowed | 0.365 |
| Codex gpt-6.1-sol, code allowed | 0.406 |

For reference, on the full test set (821,188 flights): baseline model F1 0.3647 (0.3844 with the final model's threshold rule), final model F1 0.3877.

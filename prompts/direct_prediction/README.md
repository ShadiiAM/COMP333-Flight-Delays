# Pipeline vs direct LLM prediction (brief section 3)

## Setup
- **Data given to the LLMs** (`scripts/make_llm_samples.py`, fixed seed):
  - 300 labelled 2018-2019 flights;
  - 2,000 random test flights (Jul-Dec 2021) **without** labels, in readable columns: date, weekday, airline, route, scheduled times, duration, distance, origin and destination weather. These are the same inputs the model sees.
- **Same flights, same metric:** the LLMs' predictions are scored with the same F1 (delayed class) as the baseline and final models (`scripts/score_direct_prediction.py`, results in [`results/direct_prediction.md`](../../results/direct_prediction.md)).
- **Three runs per LLM:**

| Run | Prompt | Tools | What it tests |
|---|---|---|---|
| **No code** (main) | `batch_{1..20}.md`: examples + 100 test rows inline, "do not write or run code" | none (verified from the logs: 0 tool calls in all 40 runs) | the LLM itself analysing the data |
| **No code, dates hidden** (control) | `anon_batch_{1..20}.md`: same rows, year and exact date removed (month + weekday kept), "earlier/later period" | none | whether the LLM uses memorised knowledge of real 2021 events |
| **Code allowed** | `code_allowed.md`: 20,000 labelled flights + the 2,000 test flights as CSV files | Python with pandas / scikit-learn / LightGBM in a sandbox, no internet | an LLM acting as a data scientist; scripts kept in `*/code_files/` |

## Results (2,000 test flights, 19.1 % delayed)
See [`results/direct_prediction.md`](../../results/direct_prediction.md) for the CIs.

| Predictor | F1 | ROC-AUC | Flagged delayed |
|---|---|---|---|
| **Final pipeline model** (3.5 M training flights) | **0.366** | **0.663** | 466 |
| Baseline model (raw data), old threshold | 0.361 | 0.660 | 377 |
| Baseline model, final threshold rule | 0.374 | 0.660 | 506 |
| Claude, no code | 0.342 | 0.637 | 543 |
| Codex, no code | 0.341 | 0.624 | 749 |
| Claude, no code, dates hidden | 0.342 | 0.632 | 541 |
| Codex, no code, dates hidden | 0.291 | 0.581 | 648 |
| Claude, code allowed (LightGBM ensemble on 20 k rows) | 0.367 | 0.653 | 490 |
| Codex, code allowed (LightGBM + spline logistic blend on 20 k rows) | 0.376 | 0.659 | 617 |
| Always "delayed" | 0.321 | n/a | 2,000 |

## Explaining the difference
1. **The trained pipeline ranks flights better than an LLM reasoning over rows.** Its AUC is 0.663, against 0.637 for Claude (difference −0.026, 95 % CI −0.054 to +0.002) and 0.624 for Codex (−0.038, −0.069 to −0.008). The LLMs used sensible rules (later departures, rain, low-cost carriers, congested destinations), but a model fitted on 3.5 M flights weighs and combines those signals more precisely. No-code F1 is 0.024 lower; that difference is not significant at n = 2,000, but it is consistent across both LLMs.
2. **LLMs reach a competitive F1 mostly by flagging more flights.** Weak signal plus F1 rewards predicting many positives: "always delayed" alone scores 0.321. Both LLMs deliberately picked thresholds around 0.2-0.3 "to favour F1".
3. **World knowledge, but not the source of Claude's score.** With dates visible, Claude cited real events: "Spirit's (NK) meltdown around 31 Jul to 8 Aug 2021" and "Southwest's disruption on 8–12 Oct 2021". Hiding the dates left its F1 unchanged (0.342 → 0.342), so its performance comes from general priors about carriers, airports and hours. Codex *dropped* to 0.291 without dates, so its no-code predictions leaned on the period.
4. **Given code, both LLMs built essentially our model on 0.6 % of the data, and tie with it.** Their advantage over our *original* model came from lower thresholds tuned on 2019 data, **including Jul-Dec 2019, the same season as the test period**, while we tuned on a quiet Jan-Jun 2021. That observation, together with both LLMs' stage 03 advice, led to the threshold rule D03-1. Together with feature selection, it closed the gap: our model went from 0.321 (an earlier version with the old threshold, not in the table) to 0.366 on these flights. On the full test set, the threshold rule alone is worth +0.017 F1 for the final model (0.3711 → 0.3877) and +0.020 for the raw-data baseline (0.3647 → 0.3844).
5. **No memorisation.** The awareness check shows neither LLM can recall individual flights, so these scores are not lookups.

## Notes
- **We started with 500 flights and extended to 2,000** (`scripts/make_llm_samples.py` keeps the first 500 identical), because 500 gave intervals too wide to interpret. Both views are reported.
- **This 2,000-flight sample is harder than average for our models.** An earlier version of the model scored 2.2 SD below its average over random samples of the same size.
- **On this sample the final model is not distinguishable from the baseline** with the same threshold rule (0.366 vs 0.374, difference not significant). On all 821,188 test flights the final model is ahead: 0.3877 vs 0.3844.

# Comparing the two LLMs

| | LLM 1 | LLM 2 |
|---|---|---|
| Model | **Claude Opus 5.5** (`claude-opus-5-5`, Anthropic) | **OpenAI Codex** `gpt-6.1-sol`, reasoning effort medium |
| Interface | Claude Code CLI 2.1.347, `claude -p`, tools disabled | codex-cli 0.177.4, `codex exec`, read-only sandbox, web search off, connectors off |
| Isolation | Empty folder outside the repo; no project files, memory or web | same |

Both got the **identical prompt** at every stage (`prompts/<stage>/*/response.prompt_sent.md`), then a **cross-critique** of the other's answer. Every run's raw event log is kept; the tool-free runs show zero tool calls.

## Stage by stage

| Stage | Where they agreed | Where they differed | Who was right (checked on our data) | What the critique round added |
|---|---|---|---|---|
| 00 Discovery | Official BTS, not Kaggle copies; NOAA GSOD for weather | Same-day weather: Claude "fine if stated", Codex "violates the task" | Both right about Kaggle copies (ours drops cancellations and 1-14 min delays). The timing issue is real: previous-day weather costs 0.013 test AUC | Codex held its timing objection; Claude proposed NOAA LCD |
| 01 Integration | GHCN ÷ 10; weather for every destination; arrival-date join; Kaggle copy for validation only | City→Meteostat: Claude (city, state) by name, Codex spatial only. Station cap: 10/25 km vs 50 km | **Weather for every destination: biggest gain** (val F1 +0.013). Claude's state-from-airport rule loses DCA/IAD weather. Claude's arrival rule misdates 27,155 flights | **Codex caught Claude's time-zone bug**; Claude rebutted Codex's 50 km radius. Claude's lag test found Denver's one-day shift |
| 02a Cleaning | Units, plausibility, GHCN-first fusion, invalid durations → NaN, keep extreme delays | Claude: zero-fill snow, drop IDs at cleaning. Codex: keep NaN, audit not drop, training-only statistics | All cleaning variants within 0.003 validation F1 of the Phase 1 rules (both predicted "≈ 0"). **Codex found a real leak** (fill values from 2021) | **Claude's critique found the 53.9 °C error** |
| 02b Transformation | Minutes since midnight, route, holidays, congestion, weather interactions, target encoding (optional) | Claude: rotation features from tail numbers (top pick). Codex: numeric IDs → categories | Shared core right: congestion counts are the best new feature (val F1 +0.0035, best AUC); route and minutes add nothing alone. Claude's rotation idea not usable with our data | Claude: Codex's 7,000-level flight-number categoricals would memorise 2018-19 schedules |
| 02c Feature selection | Drop FD-redundant columns, `Year`, `Tail_Number`, raw IDs | Claude list A (31) vs Codex (35, keeps `day_of_month`, `day_of_year`, wind direction) | Both lists beat Phase 1's (val F1 +0.009 to +0.013). **Codex's list best on validation (chosen)**; Claude's would have scored higher on test | **Claude found a bug in our transformation code** (`dest_freezing_precip` coded "unknown" as 0) |
| 03 Modelling | No SMOTE; natural class balance + threshold tuning; time split only; reweight validation to a prior fixed in advance | Claude's top change: refit on train + 2021 H1. Codex: season-aware threshold, class weight 2 | Reweighting validation to the 18.2 % training rate: +0.017 test F1 for the final model, and +0.020 for the baseline, so it is not a gain from data preparation | Claude on Codex: its 'single change' improves stability, not F1 |
| 04 Testing | Parity SQL vs pandas, allowlist, single-feature scan, fixed evaluation set, seeds, threshold from validation only | Claude: provenance table, manifest hashes. Codex: shuffled-label check, hand-built confusion-matrix tests | Implemented from both: manifest (Claude), shuffled labels (Codex) | |

## Overall pattern

- **Claude** gave concrete, testable, evidence-citing answers: lag tests, sample-row evidence, exact lists. That also made its mistakes easy to test and catch (state source, arrival rule). It knew our Kaggle datasets' schemas from training (awareness check).
- **Codex** was more cautious and principled: availability, leakage, "fit on training only". It hedged and declined to guess. Its strictness found two real problems: the time-zone bug and the climatology leak. Some advice was impractical at our scale (forecast archives; 50 km radius; never using city names).
- **Did working with both help? Yes.** Five problems were found because one LLM checked the other, spotted an error in our work, or proposed a test:
  1. fill values that used test-period weather (fixed);
  2. the `dest_freezing_precip` bug (fixed);
  3. Claude's time-zone error in the arrival-date rule (corrected, but the arrival-date join was not adopted);
  4. the 53.9 °C reading (documented; the fix was left out because validation did not improve);
  5. Denver's one-day shift in Meteostat (documented and left out, for the same reason).

## Direct prediction (section 3 of the brief)

See [`direct_prediction.md`](direct_prediction.md). Both LLMs reasoning without code roughly match the trained model's F1 on 2,000 test flights, but rank flights worse: ROC-AUC is 0.026 lower for Claude (95 % CI −0.054 to +0.002) and 0.038 lower for Codex (−0.069 to −0.008). Claude cited real 2021 airline meltdowns, yet scored the same with the dates hidden. With code allowed, both built a LightGBM on 20,000 rows and beat our model's original threshold by using lower thresholds tuned on 2019 data, including the same season as the test period. That pointed us to the threshold rule (D03-1). With that rule the three are statistically tied, and so is the raw-data baseline.

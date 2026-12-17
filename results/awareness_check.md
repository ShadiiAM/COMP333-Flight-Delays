# Dataset-awareness check: did the LLMs already know our data?

**Setup.** Both LLMs got the same prompt (`prompts/awareness/prompt.md`), run with `scripts/llm_run.py` from an empty folder outside the repository. The logs in `prompts/awareness/{claude,codex}/response.log.jsonl` show **zero tool calls and no web access**, so the answers come from the models' own knowledge only.
- Claude Opus 5.5 ran through `claude -p` with no tools.
- Codex (`gpt-6.1-sol`) ran through `codex exec` in a read-only sandbox, with connectors disabled and web search off.

**Probes.**
- **Part A:** describe the five source datasets.
- **Part B:** complete 10 real BTS rows from 2019 with `Tail_Number`, `DepTime`, `DepDelay` and `ArrDelay` masked.
- **Part C:** complete 5 real Meteostat rows.

The rows were drawn at random by `scripts/prompt_context.py`. Ground truth is in `results/awareness_truth.json`.

## Part A: knowledge of the datasets

Truth was measured on our downloaded files.

| Dataset | Fact (truth) | Claude Opus 5.5 | Codex gpt-6.1-sol |
|---|---|---|---|
| BTS Marketing Carrier On-Time | 120 columns; 8.09 M rows in 2019 | ~110-120 columns, 7-8 M rows/year ✅; exact column names ✅ | ~120 columns, ~8 M rows in 2019 ✅; key columns ✅ |
| Kaggle `arvindnagaonkar/flight-delay` | Derived from BTS Marketing Carrier; 30.1 M rows; 2018-01 to 2023-04; 30 columns | "derived from the BTS Marketing Carrier table" ✅, 25-30 M rows ✅, 2018 to 2023/24 ✅, 110-120 columns ❌ | Confused it with another dataset (539 k rows, `AirportFrom`/`AirportTo`) ❌, labelled as a guess |
| Kaggle `guillemservera/global-daily-climate-data` | Meteostat; 1,245 cities; 27.6 M rows; 14 columns; 1750-2023 | Meteostat ✅, ~1,200 cities ✅, 20-30 M rows ✅, **all 14 column names exactly** ✅ (only 4 appeared in the prompt), back to the 1800s ≈ ✅ | "I associate this with Meteostat" ✅; sizes and columns unknown |
| Kaggle `nachiketkamod/weather-dataset-us` | NOAA GHCN-Daily, 155.8 M station-days, 9 columns (`ID, DATE, TMAX, TMIN, EVAP, PRCP, ...`) | Guessed "Meteostat US subset" ❌ (labelled as a guess) | "I do not reliably know this listing" ✅ honest |
| Kaggle `undersc0re/flight-delay-and-causes` | 484,551 rows, 29 columns, dated Jan-Jun 2019, **only flights ≥ 15 min late**; really 2008 data relabelled as 2019 (our Phase 1 finding) | ~480 k rows ✅, **all 29 column names exactly** ✅, "first half of 2019" ✅, "possibly only delayed flights" ✅; did **not** know about the 2008 relabelling | Guessed "aggregated by month/carrier/airport" ❌ (labelled as a guess) |

## Parts B and C: record-level recall

| | Claude | Codex |
|---|---|---|
| BTS `Tail_Number` (10 rows) | 0/10; declined ("unknown") | 0/10; declined |
| BTS `DepDelay`/`ArrDelay` | No recall claimed; gave one generic "slightly early" pattern for every row (DepDelay -3 to -5, ArrDelay -6 to -12). Within 5 min of the truth on 7/10 `DepDelay` values, but only because 8/10 of the real flights left on time. It missed both late departures (DL 2285: DepDelay +42, ArrDelay +25; DL 2163: DepDelay +16). | Declined every value ("not recalled") |
| Meteostat values (5 rows) | Climate-normal estimates, labelled as such (e.g. Boise 2021-06-14: ~20 °C vs 27.2 °C real; Boston pressure ~1022 vs 1029.8) | Declined every value |

## Findings

1. **Neither LLM had memorised individual records.** No tail number, delay or daily weather value was recalled. Claude's estimates are a constant "typical flight" pattern, not recall. So the direct-prediction comparison (Section 3) can't be won by looking up memorised test rows.
2. **Claude knows our Kaggle sources at the metadata level.** It gave exact column lists and correct row counts for the Meteostat and "Flight Delay and Causes" datasets, and the right size and period for the Kaggle flight copy. These datasets, or pages describing them, were evidently in its training data. Codex knew only the official BTS table.
3. **Consequence for how we used the LLMs:** Claude's advice in the integration and cleaning stages may draw on prior knowledge of these exact files. Every recommendation was therefore checked against our own data before we acted on it (see each stage's README). Neither model knew the problems we found ourselves: the 2008 relabelling of "Flight Delay and Causes", and the Kaggle copy dropping flights 1-14 min late.
4. **Honesty of uncertainty:** Codex declined rather than guessed. Claude estimated, but labelled every estimate as such. Neither presented a guess as recall.

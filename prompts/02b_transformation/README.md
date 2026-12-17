# Stage 02b: data transformation

**Files:**
- `prompt.md`, plus `context.md`: the 60 cleaned columns with type, cardinality, nulls and examples.
- `{claude,codex}/response.md`: the answers; cross-critiques; raw logs (0 tool calls).

## What we asked
Which transformations would help a gradient-boosted tree. Specifically:
- how to encode the high-cardinality categoricals;
- which derived features to build from existing columns only, and which need statistics learned on training data;
- how to represent time, overnight flights and time zones;
- what will not transfer from 2018-19 to 2021;
- the predicted F1 effect of each.

The prompt gave the scores so far (baseline 0.3539 → cleaning 0.3567) and noted that `CRSDepTime`/`CRSArrTime` were still 'HHMM' text treated as categories.

## What the LLMs recommended

| # | Claude | Codex |
|---|---|---|
| 1 | Shared train-only categorical dtypes (a correctness check) | HHMM → minutes since midnight, plus hours |
| 2 | HHMM → minutes since midnight | Numeric IDs (DOT IDs, airport IDs, WAC) → categorical |
| 3 | `Tail_Number` → frequency + aircraft-rotation features | Directed route `Origin→Dest` |
| 4 | Aircraft rotation: leg of day, scheduled turnaround ("likely the strongest new signal") | Airline-qualified flight number |
| 5 | Congestion: scheduled departures per origin per hour/day | Hour, overnight flag, elapsed/distance combinations |
| 6 | Calendar: day of year, distance to holidays | Calendar: day of year, holidays |
| 7 | Overnight flag, time-zone offset | Weather interactions, destination coverage |
| 8 | Route with out-of-fold target encoding | Training-fitted frequency and schedule-load features |
| 9 | Weather interactions: freezing precipitation, worst of origin/dest, anomaly vs climate | Cross-fitted target encoding (optional) |
| 10 | Wind direction sin/cos | Cyclic day of year, wind direction |

**Cross-critique.**
- **Claude on Codex:** turning flight numbers into 7,000-level categoricals memorises 2018-19 schedules. The numeric ranges carry real structure: regional flights use 3000-6000. `Tail_Number` as a native categorical is the classic overfitting case.
- **Codex on Claude:** rotation and turnaround features rely on unverified availability assumptions. The F1 forecasts are over-confident.

## How we validated it
- Each proposal was implemented as a switch in `pipeline.transform` (`EXTRA_TRANSFORM_STEPS`) and measured alone, on top of the core transformations, and then all together.
- **Congestion counts are counted on the full published schedule, cancellations included,** so a low count cannot reveal a bad-weather day. Claude raised this condition in stage 02c; we checked it in `schedule_load`.
- **The temperature anomaly uses a training-years-only climatology.**
- **Not built: Claude's top pick, aircraft rotation.** Our data holds only flights *departing* the 18 scoped airports, so most inbound legs of an aircraft are missing. `Tail_Number` is also the aircraft that actually flew, after any swap: information that may postdate the schedule (Codex's objection).
- **Target encoding not built:** both LLMs called it optional, and LightGBM's native categoricals already cover airports and airlines.

## What we changed, and why (human judgment)
- **D02b-1:** all six transformations added as **candidates**; feature selection (02c) keeps the useful ones. Each new feature was checked for leakage first.
- **D02b-2:** no aircraft-rotation features: inbound legs are missing from our data, and the tail number can change on the day.
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect
Phase 1 integration and cleaning; core transformations = parsed hours/minutes, cyclic hour/month, weekend, temperature range, destination-in-scope.

| Variant (suggested by) | Validation F1 | Validation PR-AUC | Test F1 | Test ROC-AUC | Test F1, threshold rule D03-1 |
|---|---|---|---|---|---|
| Core transformations only | 0.3360 | | 0.3618 | 0.6671 | |
| + congestion counts (both) | **0.3395** | **0.2897** | 0.3512 | **0.6697** | **0.3768** |
| + weather interactions (both) | 0.3377 | 0.2796 | 0.3521 | 0.6656 | 0.3750 |
| + holidays / day of year (both) | 0.3365 | 0.2796 | 0.3578 | 0.6690 | 0.3765 |
| + numeric IDs as categories (Codex) | 0.3360 | 0.2779 | 0.3578 | 0.6667 | 0.3742 |
| + minutes since midnight (both) | 0.3348 | 0.2747 | 0.3531 | 0.6673 | 0.3747 |
| + route (both) | 0.3328 | 0.2750 | 0.3580 | 0.6660 | 0.3710 |
| + all six | 0.3377 | 0.2861 | 0.3567 | 0.6688 | 0.3724 |

**Reading it.** Congestion counts (scheduled load) are the one clearly useful new feature: the best validation F1, PR-AUC and test AUC. Route and minutes-since-midnight add nothing over the existing hour and airport features, as Claude's critique predicted for redundant encodings. The test F1 column at the plain validation threshold moves erratically. The last column applies the agreed threshold rule and is more stable; see `results/threshold_rules.csv`.

## Two-LLM comparison
- **Agreement:** on 6 of 10 items: minutes, route, calendar, congestion, weather interactions, optional target encoding.
- **Claude's distinctive idea (rotation)** was the one we could not use with our data.
- **Codex's distinctive idea (IDs as categories)** measured as no change, which confirms Claude's critique of it.
- **Working with both helped:** the shared core was right, and each critique correctly flagged the other's riskiest proposal.

# Stage 01: data integration

**Files:**
- `prompt.md`: the prompt; `context.md` holds real schemas and sample rows, made by `scripts/prompt_context.py`.
- `{claude,codex}/response.md`: the answers.
- Cross-critiques; raw logs (0 tool calls).

## What we asked
How to integrate six sources into one model table: BTS flights, Meteostat, GHCN, OurAirports, Kaggle "Flight Delay and Causes" and Kaggle "Flight Delay". Specifically: keys, station matching, date keys, conflicts between the weather sources, entity-resolution problems, what to do with the Kaggle flight copy, post-integration checks, and functional dependencies.

## What the LLMs recommended (main points)

| Topic | Claude | Codex |
|---|---|---|
| GHCN units | Tenths of °C / mm, with evidence from the sample rows (TMAX 283 at Fort Lauderdale) | Tenths "plausible", but the Kaggle file is undocumented, so verify |
| City → Meteostat | Match on (city, **state**): "Augusta" in Meteostat is Augusta, **Maine** (snow depth 254 mm) | "Never join on city names"; use spatial matching to the city coordinates (≤ 50 km) |
| Where the state comes from | "Use the `*State` column" | (n/a) |
| Station matching | Nearest GHCN `USW` station, ≤ 10 km (25 km fallback), ≥ 90 % coverage | Nearest within 50 km; coverage judged on training years only |
| Destination weather | Match stations for **every** airport; join on the **local arrival date** (`CRSArrTime < CRSDepTime` → next day) | Every airport; local arrival date **via time zones** |
| Kaggle "Flight Delay" | A BTS derivative; use only as a consistency check (5.16 M vs 6.25 M rows: the missing ones are probably cancellations) | Validation only; not an independent source |
| Weather sources | GHCN first, Meteostat fallback; run a **lag test** (−1/0/+1 day) to detect day-boundary shifts | NOAA first, Meteostat fallback; the sources may not be independent |

**Cross-critique.**
- **Codex on Claude:** its arrival-date rule is unsafe across time zones; FDs such as `(Origin, Dest) → tz offset` fail under DST.
- **Claude on Codex:** 50 km is too loose in multi-airport metros; a WMO→WBAN crosswalk links Meteostat to GHCN; the schema is over-engineered.

## How we validated it

| Claim | Check on our data | Result |
|---|---|---|
| (city, state) matching needed | Name-only matching (Phase 1 analysis) | 8 of 40 cities matched wrongly (Springfield, Columbia, Jackson, …; `docs/SUMMARY.md`): **Claude right** |
| State from the `*State` column (Claude) | `integrate(state_from="airport_state")` | **DCA and IAD lose Washington's Meteostat station** (the airports are in VA): **Claude wrong** |
| Spatial matching to city coordinates (Codex) | `integrate(meteostat_match="nearest_centroid")` | Same stations for all 18 airports as (city, state); both rules agree |
| 10 / 25 / 50 km station cap | Station distances | For the 18 departure airports, only AZA (35 km) is affected. **Not re-checked for all destinations at the time:** 23 of them are more than 40 km from their station, five more than 1,600 km. **Both LLMs right** |
| Weather for every destination | `integrate(weather_airports="all")` | 294 airports get a GHCN station; flights with destination weather go from 18.6 % to **99.5 %** |
| Claude's arrival-date rule | `arrival_day_offset(rule="simple")` vs the exact rule | **27,155 flights put on the wrong day** (e.g. ATL→BHM 19:03→19:00 is the same day): **Codex's critique was right** |
| Lag test between the sources (Claude) | Mean abs. difference of daily Tmax at lags −1/0/+1 | ATL, BOS, PHX, HNL: 0.00 °C at lag 0, so Meteostat is GHCN's own data (Codex's "not independent" point). **Denver: 3.72 °C at lag 0 vs 1.58 °C at +1**: Meteostat's Denver record is shifted by one day (97 of the 98 large conflicts). This feeds a new cleaning step (stage 02a). |
| Kaggle copy = cancellations missing | Phase 1 record linkage | Also every flight 1-14 min late is missing, which neither LLM predicted |

## What we changed, and why (human judgment)
- **Adopted weather for every destination airport (D01-1):** the largest gain of the project.
- **Rejected** Claude's state-from-airport rule (D01-3) and the arrival-date join (D01-2: no validation gain). We kept the exact arrival-date rule in the code as the correct version.
- **No station cap (D01-5), which the final review showed to be a mistake for distant destinations; kept the (city, state) match (D01-4).**
- **Turned Claude's lag test into a cleaning step** (stage 02a).
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect
All rows use the full Phase 1 preparation; only the integration changes.

| Variant | Validation F1 | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Phase 1 integration (18 airports, departure date) | 0.3354 | 0.3601 | 0.6674 |
| **Weather for every destination** (both LLMs) | **0.3486** | **0.3674** | **0.6765** |
| Destination weather on the exact local arrival date (both LLMs) | 0.3349 | 0.3525 | 0.6663 |
| … with Claude's simple clock rule | 0.3356 | 0.3597 | 0.6677 |
| State from the airport column (Claude) | 0.3349 | 0.3580 | 0.6670 |

## Two-LLM comparison
- **Claude** was more concrete: it cited evidence from the sample rows and proposed testable checks, the lag test being the most valuable. It also made two checkable mistakes, the state source and the arrival rule.
- **Codex** was more cautious: it flagged uncertainty everywhere, and its time-zone objection was correct. But some rules were impractical: never using city names leaves Meteostat unusable without a proxy.
- **Working with both helped:** each critique found a real error in the other. Claude's lag test, run on our data, found an error in the data itself.

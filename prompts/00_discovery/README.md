# Stage 00: data discovery (optional stage)

**Files:**
- `prompt.md`: the prompt.
- `{claude,codex}/response.md`: the answers.
- `codex/critique_of_claude.md`, `claude/critique_of_codex.md`: the cross-critiques.
- `*.log.jsonl`, `*.meta.json`: raw logs; tool calls = 0 for every run.

**LLMs:**
- Claude Opus 5.5 (`claude-opus-5-5`, via `claude -p`, no tools).
- OpenAI Codex `gpt-6.1-sol` (codex-cli 0.177.4, read-only sandbox, web search off).

Both ran from an empty folder outside the repository, so neither could see our code, data or Phase 1 choices.

## What we asked
Which public datasets to use for flights, weather, airport metadata and airline names, for 2018-2021. What each one's pitfalls are, which flight source to choose (official vs Kaggle copies), and what to check after downloading. The prompt says nothing about the sources we actually used in Phase 1.

## What the LLMs recommended

| Topic | Claude | Codex |
|---|---|---|
| Flights | Official BTS Reporting Carrier PREZIP files; Kaggle copies only for exploration, as they "may drop… cancelled flights" | Official BTS Reporting Carrier; avoid Kaggle copies |
| Weather | NOAA GSOD (airport stations, pressure, ICAO link), optionally GHCN snowfall | NOAA GSOD |
| Airports | BTS Master Coordinate table + OurAirports | OurAirports |
| Airline names | BTS lookup tables | BTS lookup tables |
| Timing | Daily weather = perfect forecast; acceptable if stated | **Same-day weather is not available before departure**: use forecasts or earlier observations |

**Cross-critique.**
- **Codex on Claude:** "disclosure does not make these features available beforehand". It also called the Marketing-vs-Reporting carrier coverage claim misleading.
- **Claude on Codex:** it names no dataset for its timing remedy, which leaves the student stuck. It proposed NOAA LCD as an even better fit than GSOD.

## How we validated it
- **Kaggle copy claim:** Phase 1 record linkage had already shown that the Kaggle "Flight Delay" copy drops every cancelled and diverted flight **and every flight 1-14 min late**. Claude's warning was right, and the real defect is worse than either LLM said.
- **Weather timing:** measured with a previous-day-weather variant (below).
- **GSOD:** not tested. Re-collecting weather was out of scope for the time left.

## What we changed, and why (human judgment)
- **Kept BTS as the flight source:** both LLMs agree, and Phase 1 proved it.
- **Kept Meteostat + GHCN rather than switching to GSOD.** We accept the LLMs' point that GSOD would be a better source: it covers every airport, which would remove our 15-city limit. It is reported as the main limitation.
- **Kept same-day weather** (decision D00-3). The task is defined with "the day's weather", which we treat as a perfect-forecast assumption. We state it explicitly and report the cost of the strict alternative.
- Decisions and reasons: `prompts/DECISIONS.md`.

## Measured effect

| Experiment | Validation F1 | Test F1 | Test ROC-AUC |
|---|---|---|---|
| Phase 1 preparation, BTS data (reference) | 0.3354 | 0.3601 | 0.6674 |
| Training rows filtered like the Kaggle copy (no 1-14 min-late flights) | 0.3379 | 0.3577 (−0.0024) | 0.6683 |
| Previous-day weather instead of same-day (Codex's strict design) | 0.3083 | 0.3578 | 0.6546 (−0.013) |

## Two-LLM comparison
- **Agreement:** almost complete on sources.
- **Codex was more rigorous on the timing issue:** it held the line through the critique.
- **Claude was more practical:** it named concrete fallbacks.
- **Working with both helped:** it was the cross-critique that made the timing issue impossible to ignore, which led to measuring it.

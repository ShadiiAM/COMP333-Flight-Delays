"""Build the samples for the direct-LLM-prediction comparison (brief section 3).

The LLM gets the dataset with the target column and predicts the label of held-out test flights.
Both the trained models and the LLMs are scored on the SAME 2,000 test flights (scripts/score_direct_prediction.py).

Writes (fixed seed):
  data/llm/train_examples.csv      300 labelled 2018-2019 flights (readable columns; inline in the no-code prompt)
  data/llm/train_large.csv         20,000 labelled 2018-2019 flights (file given to the code-allowed run)
  data/llm/test_features.csv       2,000 test flights (Jul-Dec 2021) without the label, ids 1..2000 (1-500 = first sample)
  data/llm/test_labels.csv         row id, bts_flight_id, label  (used only for scoring, never shown to an LLM)
  prompts/direct_prediction/batch_{1..20}.md  no-code prompts: examples + 100 test rows each
  prompts/direct_prediction/anon_batch_{1..20}.md  control: same rows with the year and exact date removed
                                                  (month + weekday kept), so world knowledge of 2021 events
                                                  cannot be used

Usage: uv run --no-sync python scripts/make_llm_samples.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flightdelay.features import ROOT
from flightdelay.pipeline import CLEAN_STEPS, TRANSFORM_STEPS, build_frame, integrate, load_raw

SEED = 2026
OUT = ROOT / "data" / "llm"
PROMPTS = ROOT / "prompts" / "direct_prediction"

READABLE = {
    "FlightDate": "date", "day_of_week": "day_of_week", "airline_code": "airline", "origin_airport": "origin",
    "dest_airport": "dest", "dep": "sched_dep", "arr": "sched_arr", "crs_elapsed_min": "sched_minutes",
    "distance_mi": "distance_mi",
    "origin_tmax_c": "origin_tmax_c", "origin_tmin_c": "origin_tmin_c", "origin_prcp_mm": "origin_precip_mm",
    "origin_snow_depth_mm": "origin_snow_mm", "origin_wind_speed_kmh": "origin_wind_kmh",
    "origin_pressure_hpa": "origin_pressure_hpa",
    "dest_tmax_c": "dest_tmax_c", "dest_prcp_mm": "dest_precip_mm", "dest_snow_depth_mm": "dest_snow_mm",
    "dest_wind_speed_kmh": "dest_wind_kmh",
}

INSTRUCTIONS = """You are given a dataset of US domestic flights with their scheduled times, route, airline and the
day's weather at the departure airport (origin) and the arrival airport (dest; empty when unknown).
The target column `delayed` is 1 when the flight arrived 15 or more minutes late, else 0.
Labelled examples come from 2018-2019; the flights to predict are from July-December 2021.

**Do not write or run any code, and do not use any tool.** Analyse the examples yourself, then predict
`delayed` (0 or 1) for every one of the {n} flights to predict. The goal is the best possible F1 score for
the delayed class (about 1 flight in 5 is delayed). Also give your estimated probability of delay.

Answer with a short explanation (at most 10 lines) of the patterns you used, then a CSV block with
exactly {n} lines after the header, in this format:

```csv
id,delayed,probability
1,0,0.12
```

=== LABELLED EXAMPLES ({n_ex} flights, 2018-2019) ===

```csv
{examples}
```

=== FLIGHTS TO PREDICT ({n} flights, July-December 2021) ===

```csv
{test}
```
"""


def readable(df: pd.DataFrame) -> pd.DataFrame:
    hhmm = lambda h, m: h.astype(int).astype(str).str.zfill(2) + ":" + m.astype(int).astype(str).str.zfill(2)  # noqa
    d = df.assign(dep=hhmm(df["crs_dep_hour"], df["crs_dep_minute"]), arr=hhmm(df["crs_arr_hour"], df["crs_arr_minute"]),
                  FlightDate=df["FlightDate"].dt.strftime("%Y-%m-%d"))
    out = d[list(READABLE)].rename(columns=READABLE)
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(1)
    return out


def main() -> None:
    raw = load_raw(ROOT / "data" / "colab")
    df = build_frame(integrate(raw, weather_airports="all"), raw["eval_ids"], CLEAN_STEPS, TRANSFORM_STEPS)
    rng = np.random.default_rng(SEED)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    ex = train.iloc[rng.choice(len(train), 300, replace=False)].sort_values("FlightDate")
    big = train.iloc[rng.choice(len(train), 20_000, replace=False)].sort_values("FlightDate")
    first = rng.choice(len(test), 500, replace=False)
    te = test.iloc[first].sort_values("FlightDate").reset_index(drop=True)
    # Extension to 2,000 flights (ids 501-2000): drawn without overlap by a second generator, so the
    # first 500 flights (and the LLM runs already made on them) stay exactly the same.
    rest = np.setdiff1d(np.arange(len(test)), first)
    more = test.iloc[np.random.default_rng(SEED + 1).choice(rest, 1500, replace=False)].sort_values("FlightDate")
    te = pd.concat([te, more.reset_index(drop=True)], ignore_index=True)
    te.insert(0, "id", np.arange(1, len(te) + 1))

    OUT.mkdir(parents=True, exist_ok=True)
    PROMPTS.mkdir(parents=True, exist_ok=True)
    ex_r = readable(ex).assign(delayed=ex["label"].astype(int).to_numpy())
    big_r = readable(big).assign(delayed=big["label"].astype(int).to_numpy())
    te_r = pd.concat([te[["id"]], readable(te)], axis=1)
    ex_r.to_csv(OUT / "train_examples.csv", index=False)
    big_r.to_csv(OUT / "train_large.csv", index=False)
    te_r.to_csv(OUT / "test_features.csv", index=False)
    te[["id", "bts_flight_id", "label"]].astype({"label": int}).to_csv(OUT / "test_labels.csv", index=False)
    for b in range(len(te_r) // 100):
        part = te_r.iloc[b * 100:(b + 1) * 100]
        (PROMPTS / f"batch_{b + 1}.md").write_text(INSTRUCTIONS.format(
            n=len(part), n_ex=len(ex_r), examples=ex_r.to_csv(index=False).strip(),
            test=part.to_csv(index=False).strip()), encoding="utf-8")
    anon = lambda d: d.assign(month=pd.to_datetime(d["date"]).dt.month).drop(columns=["date"])  # noqa: E731
    ex_a, te_a = anon(ex_r), anon(te_r)
    text_a = (INSTRUCTIONS.replace("Labelled examples come from 2018-2019; the flights to predict are from July-December 2021.",
                                   "Labelled examples come from an earlier period; the flights to predict are from a later period.")
              .replace(" flights, 2018-2019) ===", " flights, earlier period) ===")
              .replace(" flights, July-December 2021) ===", " flights, later period) ==="))
    for b in range(len(te_r) // 100):
        part = te_a.iloc[b * 100:(b + 1) * 100]
        (PROMPTS / f"anon_batch_{b + 1}.md").write_text(text_a.format(
            n=len(part), n_ex=len(ex_a), examples=ex_a.to_csv(index=False).strip(),
            test=part.to_csv(index=False).strip()), encoding="utf-8")
    print(f"examples {len(ex_r)} ({ex_r.delayed.mean():.1%} delayed), test {len(te_r)} "
          f"({te['label'].mean():.1%} delayed), large {len(big_r)}")


if __name__ == "__main__":
    main()

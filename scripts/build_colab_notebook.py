"""Generate notebooks/final_pipeline.ipynb, the Colab notebook with ONLY the final agreed pipeline.

The notebook is self-contained: it inlines the exact source of src/flightdelay/evaluation.py and
src/flightdelay/pipeline.py (so it can never drift from the tested code), downloads the 120 MB raw
extracts from the GitHub release, and runs one section per stage, printing the main metric (F1 of the
delayed class) after each data-preparation step. It ends by scoring the baseline model, the final model
and the direct LLM predictions on the same test flights.

Usage: uv run --no-sync python scripts/build_colab_notebook.py
Local check: jupyter nbconvert --to notebook --execute notebooks/final_pipeline.ipynb (with data/colab present)
"""

from __future__ import annotations

import json
import re

from flightdelay.features import ROOT

REPO = "ShadiiAM/COMP333-Flight-Delays"
RELEASE_TAG = "data-v1"
DATA_FILES = ["flights", "ghcn_daily", "meteostat_daily", "meteostat_cities", "airports", "airline_names", "eval_ids"]


def src(path: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    text = re.sub(r"^from flightdelay\.evaluation import .*$", "# (evaluation helpers defined in the cell above)",
                  text, flags=re.M)
    return text.strip()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()}


CELLS = [
    md(f"""
# Predicting flight delays from weather: the final LLM-assisted pipeline

COMP 333 (Concordia University, Fall 2026)

**Team**
- Shadi Marzouk
- George Aziz
- Omar Chabti
- Benny Liu
- Marc-Yves Malchev
- Michael Palermo

**Task.** Binary classification: will a US domestic flight arrive 15+ minutes late (BTS `ArrDel15`)?
Inputs are known before departure: schedule, airline, route, and the day's weather at both airports.
Flights departing 18 airports in 15 US cities, 2018-2021.

**Main metric: F1 of the delayed class** on a fixed test set (Jul-Dec 2021), with the decision threshold chosen
on validation (Jan-Jun 2021). Training: 2018-2019.

This notebook contains only the final pipeline agreed after the stage-by-stage work with two LLMs
(Claude Opus 5.5 and OpenAI Codex gpt-6.1-sol). The prompts, both LLMs' answers, the critiques, the validation
and the decisions are in the repository: https://github.com/{REPO} (folder `prompts/`, results in `results/`).

Runtime: plan for an hour or more on the free Colab CPU runtime (four LightGBM fits on 3.5 M flights). Memory peaks at
about 7 GB. Progress and memory use are printed after each stage.
"""),
    md("## 0. Setup: libraries and the raw data (120 MB of Parquet, downloaded from the GitHub release)"),
    code(f"""
!pip -q install lightgbm==4.7.0 pyarrow scikit-learn pandas
import csv, gc, hashlib, os, urllib.request
BASE = "https://github.com/{REPO}/releases/download/{RELEASE_TAG}/"
RAW = "https://raw.githubusercontent.com/{REPO}/main/"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def fetch(url, path, digest=None):
    # Download to a temporary name and rename only when complete and correct, so an interrupted or
    # damaged download is simply fetched again on the next run.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path) and (digest is None or sha256(path) == digest):
        return
    urllib.request.urlretrieve(url, path + ".part")
    if digest is not None and sha256(path + ".part") != digest:
        raise ValueError(path + " does not match the published SHA-256")
    os.replace(path + ".part", path)

# The extracts must be byte-identical to the ones the local results were computed on.
fetch(RAW + "data/colab_manifest.csv", "data/colab_manifest.csv")
with open("data/colab_manifest.csv") as fh:
    digests = {{row["file"]: row["sha256"] for row in csv.DictReader(fh)}}
for name in {DATA_FILES!r}:
    path = f"data/colab/{{name}}.parquet"
    fetch(BASE + name + ".parquet", path, digests[name + ".parquet"])
    print(f"{{name:18s}} {{os.path.getsize(path) / 1e6:7.1f}} MB")
print("all extracts match data/colab_manifest.csv (SHA-256)")
for name in ["test_labels.csv", "llm_predictions.csv"]:
    fetch(RAW + "data/llm/" + name, "data/llm/" + name)
"""),
    md("Evaluation helpers (`src/flightdelay/evaluation.py`, inlined verbatim)."),
    code(src("src/flightdelay/evaluation.py")),
    md("The pipeline (`src/flightdelay/pipeline.py`, inlined verbatim). Every preparation step is a named switch; "
       "`FINAL` at the bottom is the agreed configuration."),
    code(src("src/flightdelay/pipeline.py")),
    md("## 1. Data integration\nSix sources linked: flights to airports (IATA code), airports to the nearest GHCN "
       "station (coordinates), cities to Meteostat on (city, state), one weather row per airport per day, flights "
       "to origin and destination weather on (airport, date)."),
    code("""
raw = load_raw("data/colab")
integ = integrate(raw, **FINAL["integ"])
a = integ["airports"]
print(f"flights {len(raw['flights']):,} | airports {len(a)} (scoped {a.in_scope.sum()}) | "
      f"airport-days of weather {len(integ['weather']):,}")
print(a[a.in_scope][["iata_code", "city_key", "ghcn_station_id", "station_distance_km", "meteostat_station_id"]]
      .round(2).to_string(index=False))
EVAL = raw["eval_ids"]
del raw
results = {}

def free_memory():
    # Return freed memory to the system (free Colab has about 12 GB) and report what is in use.
    import ctypes, sys
    gc.collect()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        with open("/proc/self/status") as fh:
            used = {k: int(v.split()[0]) / 1e6 for k, v in (x.split(":", 1) for x in fh) if k in ("VmRSS", "VmHWM")}
        print(f"    memory: {used['VmRSS']:.1f} GB in use, peak so far {used['VmHWM']:.1f} GB", flush=True)

def stage(name, clean=(), transform=(), features=None, params=None, threshold_prior=None):
    df = build_frame(integ, EVAL, clean, transform)
    feats = candidate_features(df) if features is None else select_features(df, list(features))
    matrices = make_matrices(df, feats)
    del df                      # training needs the memory
    free_memory()
    print(f"    training on {len(feats)} features ...", flush=True)
    r = train_eval(matrices, params=params, threshold_prior=threshold_prior)
    del matrices, r["booster"]
    results[name] = r
    base = results.get("baseline")
    delta = "" if base is None or name == "baseline" else f"   delta vs baseline {r['test_f1'] - base['test_f1']:+.4f}"
    print(f"{name:18s} {len(feats):3d} features | validation F1 {r['valid_f1']:.4f} | TEST F1 {r['test_f1']:.4f}"
          f" | test ROC-AUC {r['test_auc']:.4f}{delta} | {r['best_iteration']} trees, {r['seconds'] / 60:.0f} min", flush=True)
    free_memory()
"""),
    md("## Baseline: integrated raw data, before any preparation\nOnly the leakage-free pre-departure columns "
       "(allowlist) are kept; no cleaning, no transformation, every column used."),
    code('stage("baseline")'),
    md("## 2a. Data preparation: cleaning"),
    code('print("cleaning steps:", FINAL["clean"])\nstage("cleaning", FINAL["clean"])'),
    md("## 2b. Data preparation: transformation"),
    code('print("transformation steps:", FINAL["transform"])\nstage("transformation", FINAL["clean"], FINAL["transform"])'),
    md("## 2c. Data preparation: feature selection"),
    code('print(len(FINAL["features"]), "features:", FINAL["features"])\n'
         'stage("feature selection", FINAL["clean"], FINAL["transform"], FINAL["features"])'),
    md("## 3. Modelling\nFinal LightGBM configuration (stage 03 decisions) on the selected features. The decision "
       "threshold is tuned on validation reweighted to the 2018-19 delay rate (18.2 %): the validation period "
       "(Jan-Jun 2021, 13.6 % delayed) is quieter than normal. The rate comes from training data. The rule was adopted "
       "after we had seen that the old threshold flagged too few delays on test flights, so the F1 below is slightly "
       "optimistic; ROC-AUC is not affected."),
    code("""
print("parameter overrides:", FINAL["params"], "| threshold: validation reweighted to", FINAL["threshold_prior"])
if FINAL["params"]:      # different model settings: retrain
    stage("final model", FINAL["clean"], FINAL["transform"], FINAL["features"], FINAL["params"],
          threshold_prior=FINAL["threshold_prior"])
else:                    # same model as the feature-selection stage: only the threshold rule changes
    r = dict(results["feature selection"])
    yv, pv = r["valid_y"], r["valid_p"]
    r["threshold"] = reweighted_threshold(yv, pv, FINAL["threshold_prior"])
    r["test_f1"] = f1_from_labels(r["test_y"], r["test_p"] >= r["threshold"])
    results["final model"] = r
    print(f"final model      threshold {r['threshold']:.4f} | TEST F1 {r['test_f1']:.4f} | test ROC-AUC {r['test_auc']:.4f}")
"""),
    md("## Improvement table (same test flights, paired bootstrap 95% CI of the delta)\nThe threshold rule alone changes F1 a "
       "lot, for the baseline too. So the table is given under both rules, and within each one the baseline and the step "
       "use the **same** rule. The delta then measures the data preparation, not the threshold. The last row is the final model."),
    code("""
import pandas as pd
b = results["baseline"]
rules = {"validation": lambda r: tune_threshold(r["valid_y"], r["valid_p"]),
         "validation reweighted to 18.2 %": lambda r: reweighted_threshold(r["valid_y"], r["valid_p"], FINAL["threshold_prior"])}
rows = []
for rule, threshold in rules.items():
    base_labels = b["test_p"] >= threshold(b)
    for step in ["cleaning", "transformation", "feature selection"]:
        r = results[step]
        assert (r["test_ids"] == b["test_ids"]).all()
        ci = bootstrap_f1(b["test_y"], r["test_p"] >= threshold(r), base=base_labels, n_boot=300)
        rows.append(dict(threshold_rule=rule, step=step, baseline=ci["f1"] - ci["delta"], new=ci["f1"], delta=ci["delta"],
                         ci=f"[{ci['delta_lo']:+.4f}, {ci['delta_hi']:+.4f}]", roc_auc=r["test_auc"]))
print(f"baseline ROC-AUC {b['test_auc']:.4f}")
pd.DataFrame(rows).round(4)
"""),
    md("## 4. Testing\nChecks that guard the reported numbers."),
    code("""
POST_DEPARTURE = {"DepTime", "DepDelay", "DepDel15", "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn", "ArrTime",
                  "ArrDelay", "ArrDel15", "Cancelled", "Diverted", "ActualElapsedTime", "AirTime", "CarrierDelay",
                  "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"}
assert not set(FINAL["features"]) & POST_DEPARTURE, "post-departure column used as a feature"
ids = [results[k]["test_ids"] for k in results]
assert all((i == ids[0]).all() for i in ids), "stages scored on different test flights"
assert len(ids[0]) == 821_188
print("OK: no post-departure feature; every stage scored on the same", len(ids[0]), "test flights")
"""),
    md("## Pipeline vs direct LLM prediction\nThe LLMs received labelled 2018-2019 examples and predicted the label "
       "of 2,000 test flights directly (prompts in `prompts/direct_prediction/`). Same flights, same metric."),
    code("""
lab = pd.read_csv("data/llm/test_labels.csv")
llm = pd.read_csv("data/llm/llm_predictions.csv")          # id + one 0/1 column per LLM run
y = lab["label"].to_numpy()
assert len(lab) == len(llm) == 2000 and set(lab["id"]) == set(llm["id"]), "incomplete LLM comparison files"
pos = pd.Series(range(len(results["final model"]["test_ids"])), index=results["final model"]["test_ids"])
table = []
for name in ["baseline", "final model"]:
    r = results[name]
    yhat = (r["test_p"] >= r["threshold"])[pos.loc[lab["bts_flight_id"]].to_numpy()]
    table.append((name, bootstrap_f1(y, yhat, n_boot=2000)))
    if name == "baseline":     # like for like: the baseline with the final model's threshold rule
        t = reweighted_threshold(r["valid_y"], r["valid_p"], FINAL["threshold_prior"])
        yhat = (r["test_p"] >= t)[pos.loc[lab["bts_flight_id"]].to_numpy()]
        table.append(("baseline, final threshold rule", bootstrap_f1(y, yhat, n_boot=2000)))
table.append(("always 'delayed'", bootstrap_f1(y, np.ones(len(y), dtype=int), n_boot=2000)))
for col in [c for c in llm.columns if c != "id"]:
    yhat = lab[["id"]].merge(llm[["id", col]], on="id")[col].to_numpy()
    table.append((col, bootstrap_f1(y, yhat, n_boot=2000)))
pd.DataFrame([dict(predictor=n, f1=b["f1"], ci=f"[{b['f1_lo']:.3f}, {b['f1_hi']:.3f}]") for n, b in table]).round(4)
"""),
]


def notebook() -> dict:
    return {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}, "colab": {"provenance": []}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    nb = notebook()
    out = ROOT / "notebooks" / "final_pipeline.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, f"({len(CELLS)} cells)")


if __name__ == "__main__":
    main()

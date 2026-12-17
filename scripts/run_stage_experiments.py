"""Run the baseline, the cumulative preparation stages and every variant we measured.

Each experiment = (cleaning steps, transformation steps, feature list, weather lag, row filter).
For each one it trains the same LightGBM (src/flightdelay/pipeline.py LGB_PARAMS), tunes the
threshold on validation and scores the fixed test set. It appends one row to
results/experiments.csv and saves the test predictions to data/experiments/<name>.parquet
(needed for the paired bootstrap in the improvement table).

Usage:
  uv run --no-sync python scripts/run_stage_experiments.py baseline clean transform select
  uv run --no-sync python scripts/run_stage_experiments.py --list
  uv run --no-sync python scripts/run_stage_experiments.py --table      # rebuild results/improvement_table.*
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

from flightdelay.evaluation import bootstrap_f1, md_table, reweighted_threshold, tune_threshold
from flightdelay.features import ROOT
from flightdelay.pipeline import (CLEAN_STEPS, CODEX_35, EXTRA_CLEAN_STEPS, EXTRA_TRANSFORM_STEPS, FINAL, PHASE1_FEATURES,
                                  TRANSFORM_STEPS, build_frame, candidate_features, fit_eval, integrate, load_raw, log)

DATA = ROOT / "data" / "colab"
PRED_DIR = ROOT / "data" / "experiments"
RESULTS = ROOT / "results"
EXP_CSV = RESULTS / "experiments.csv"

ALL_CLEAN, ALL_TRANSFORM = tuple(CLEAN_STEPS), tuple(TRANSFORM_STEPS)


def without(steps: tuple[str, ...], *drop: str) -> tuple[str, ...]:
    assert all(d in steps for d in drop), drop
    return tuple(s for s in steps if s not in drop)


@dataclass
class Exp:
    stage: str                      # baseline | cleaning | transformation | feature_selection | discovery | ...
    description: str
    clean: tuple[str, ...] = ()
    transform: tuple[str, ...] = ()
    features: Callable[[pd.DataFrame], list[str]] | list[str] | None = None   # None = every candidate column
    lag: int = 0
    train_filter: Callable[[pd.DataFrame], np.ndarray] | None = None          # extra filter on training rows
    suggested_by: str = "-"
    extra_features: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    params: dict = field(default_factory=dict)
    integ: dict = field(default_factory=dict)  # options for pipeline.integrate (default = Phase 1 rules)
    dest_date: str = "departure"
    threshold_prior: float | None = None       # stage 03: threshold tuned on validation reweighted to this rate
    allow_leakage: bool = False                # only for the leakage demonstration
    refit: bool = False                        # stage 03: refit on train + validation before scoring test


EXPERIMENTS: dict[str, Exp] = {
    # ---- the cumulative path (Phase 1 rules; replaced by the agreed steps as stages are decided)
    "baseline": Exp("baseline", "integrated raw data, pre-departure columns only, nothing prepared"),
    "clean": Exp("cleaning", "baseline + all cleaning steps", clean=ALL_CLEAN),
    "transform": Exp("transformation", "cleaning + all transformation steps", clean=ALL_CLEAN, transform=ALL_TRANSFORM),
    "select": Exp("feature_selection", "transformation + Phase 1 feature list (30)", clean=ALL_CLEAN,
                  transform=ALL_TRANSFORM, features=PHASE1_FEATURES),
    # ---- stage 00: what if we had trained on the Kaggle copy (drops flights 1-14 min late)?
    "kaggle_copy_train": Exp("discovery", "training rows filtered like the Kaggle copy (no flight 1-14 min late)",
                             clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                             train_filter=lambda d: ~d["ArrDelay"].between(1, 14).to_numpy(),
                             suggested_by="both warned against unofficial copies"),
    # ---- stage 01: integration choices the LLMs proposed (on top of the full Phase 1 preparation)
    "integ_dest_all_airports": Exp("integration", "weather for every destination airport, not only the 18 scoped",
                                   clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                                   integ=dict(weather_airports="all"), suggested_by="Claude + Codex"),
    "integ_dest_arrival_date": Exp("integration", "destination weather on the scheduled local arrival date",
                                   clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                                   dest_date="arrival", suggested_by="Claude + Codex"),
    "integ_state_from_airport": Exp("integration", "Meteostat matched with the airport's state column (DCA/IAD -> VA)",
                                    clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                                    integ=dict(state_from="airport_state"), suggested_by="Claude"),
    "integ_dest_arrival_simple": Exp("integration", "destination weather on arrival date, simple clock rule (Claude)",
                                     clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                                     dest_date="arrival_simple", suggested_by="Claude (rule criticised by Codex)"),
    # ---- stage 02a: cleaning alternatives (measured at the cleaning stage: no transformation, all columns)
    "clean_keep_snow_nan": Exp("cleaning", "snow depth missing stays NaN (no zero fill, no flag)",
                               clean=without(ALL_CLEAN, "weather_snow_rules"), suggested_by="Codex"),
    "clean_keep_wind_pressure_nan": Exp("cleaning", "wind/pressure gaps stay NaN (no interpolation/monthly mean)",
                                        clean=without(ALL_CLEAN, "weather_fill_wind_pressure"), suggested_by="Codex"),
    "clean_no_imputation": Exp("cleaning", "no weather imputation at all (precip, wind, pressure, snow stay NaN)",
                               clean=without(ALL_CLEAN, "weather_fill_precip", "weather_fill_wind_pressure",
                                             "weather_snow_rules"), suggested_by="Codex"),
    "clean_climatology_train_only": Exp("cleaning", "monthly fill values computed from 2018-2019 only (no 2020-21 info)",
                                        clean=ALL_CLEAN + ("climatology_from_train_years",),
                                        suggested_by="Codex (leakage point)"),
    "clean_no_source_fusion": Exp("cleaning", "both weather sources kept as separate columns (no GHCN-first fusion)",
                                  clean=without(ALL_CLEAN, "weather_source_fallback"), suggested_by="Codex"),
    "clean_keep_inconsistent": Exp("cleaning", "keep the 131 labelled training rows with inconsistent times",
                                   clean=without(ALL_CLEAN, "drop_inconsistent_train"), suggested_by="Codex"),
    "clean_duration_nan": Exp("cleaning", "invalid scheduled durations -> NaN instead of route median",
                              clean=ALL_CLEAN + ("invalid_duration_to_nan",), suggested_by="Claude + Codex"),
    # ---- weather timing: strictly pre-departure (previous day's weather)
    "final_weather_lag1": Exp("feature_definition", "previous day's weather instead of same-day (strictly known "
                              "before departure)", clean=ALL_CLEAN, transform=ALL_TRANSFORM, features=PHASE1_FEATURES,
                              lag=1, suggested_by="Codex (priority 1), Claude (optional)"),
    # ---- stage 02a: new cleaning steps found while validating the LLM advice
    "clean_align_meteostat": Exp("cleaning", "Phase 1 cleaning + Meteostat day alignment (Denver +1 day) + diurnal check",
                                 clean=ALL_CLEAN + EXTRA_CLEAN_STEPS,
                                 suggested_by="Claude's lag test (stage 01) + Claude critique (53.9 degC)"),
    # ---- stage 02b: transformations proposed by the LLMs (each on top of cleaning + Phase 1 transforms)
    **{f"tf_{step}": Exp("transformation", f"Phase 1 transformations + {step}", clean=ALL_CLEAN,
                         transform=ALL_TRANSFORM + (step,), suggested_by="Codex" if step == "ids_as_categories"
                         else "Claude + Codex") for step in EXTRA_TRANSFORM_STEPS},
    "tf_all_llm": Exp("transformation", "Phase 1 transformations + all six LLM transformations", clean=ALL_CLEAN,
                      transform=ALL_TRANSFORM + EXTRA_TRANSFORM_STEPS, suggested_by="Claude + Codex"),
    # ---- verification: leakage demonstration
    "leak_depdelay": Exp("testing", "final features + DepDelay (post-departure) -- leakage demo", clean=ALL_CLEAN,
                         transform=ALL_TRANSFORM, features=PHASE1_FEATURES + ["DepDelay"], allow_leakage=True),
}

# ---------------------------------------------------------------- final path (decisions in prompts/DECISIONS.md)
# Feature-selection candidates proposed in stage 02c.
FS_CLAUDE_A = [
    "month", "day_of_week", "days_to_holiday", "crs_dep_min", "crs_arr_min", "crs_elapsed_min", "distance_mi",
    "airline_code", "Operating_Airline", "origin_airport", "dest_airport",
    "origin_day_departures", "origin_hour_departures", "dest_day_arrivals_from_scope",
    "origin_tmax_c", "origin_tmin_c", "origin_prcp_mm", "origin_snow_depth_mm", "origin_wind_speed_kmh",
    "origin_pressure_hpa", "origin_freezing_precip", "origin_tmax_anomaly_c",
    "dest_tmax_c", "dest_tmin_c", "dest_prcp_mm", "dest_snow_depth_mm", "dest_wind_speed_kmh", "dest_pressure_hpa",
    "dest_freezing_precip", "max_prcp_mm", "max_snow_depth_mm",
]
FINAL_TRANSFORM = ALL_TRANSFORM + EXTRA_TRANSFORM_STEPS
_F = dict(integ=FINAL["integ"])
EXPERIMENTS.update({
    "final_baseline": Exp("baseline", "integrated raw data (all-destination weather), nothing prepared", **_F),
    "final_clean": Exp("cleaning", "decided cleaning (Phase 1 rules + training-years climatology)",
                       clean=FINAL["clean"], **_F),
    "final_clean_align": Exp("cleaning", "decided cleaning + Meteostat date alignment + diurnal check",
                             clean=FINAL["clean"] + EXTRA_CLEAN_STEPS, **_F),
    "final_transform": Exp("transformation", "decided cleaning + Phase 1 and all six LLM transformations",
                           clean=FINAL["clean"], transform=FINAL_TRANSFORM, **_F),
    "final_fs_phase1": Exp("feature_selection", "Phase 1 30-feature list", clean=FINAL["clean"],
                           transform=FINAL_TRANSFORM, features=PHASE1_FEATURES, **_F),
    "final_fs_claude_a": Exp("feature_selection", "Claude list A (31)", clean=FINAL["clean"],
                             transform=FINAL_TRANSFORM, features=FS_CLAUDE_A, suggested_by="Claude", **_F),
    "final_fs_codex_35": Exp("feature_selection", "Codex list (35)", clean=FINAL["clean"],
                             transform=FINAL_TRANSFORM, features=CODEX_35, suggested_by="Codex", **_F),
})


def final_exp(stage: str, description: str, **kw) -> Exp:
    """An experiment on the agreed final pipeline (pipeline.FINAL), read at run time."""
    base = dict(clean=FINAL["clean"], transform=FINAL["transform"], features=FINAL["features"], integ=FINAL["integ"],
                params=dict(FINAL["params"]), threshold_prior=FINAL.get("threshold_prior"))
    base["params"].update(kw.pop("params", {}))
    base.update(kw)
    return Exp(stage, description, **base)


EXPERIMENTS.update({
    # the rows of the final improvement table (stage protocol: plain validation threshold)
    "final_select": final_exp("feature_selection", "agreed cleaning + transformation + selected features",
                              threshold_prior=None),
    # stage 03: modelling, on the agreed features, with the agreed threshold rule (D03-1)
    "final_model": final_exp("modeling", "final features + threshold tuned on validation reweighted to "
                             f"{FINAL['threshold_prior']:.1%}"),
    "final_model_cw2": final_exp("modeling", "final model + positive-class weight 2 (Codex)",
                                 params=dict(scale_pos_weight=2.0), suggested_by="Codex"),
    "final_model_lr003": final_exp("modeling", "final model + learning rate 0.03 (Claude)",
                                   params=dict(learning_rate=0.03), suggested_by="Claude"),
    "final_model_seed1": final_exp("verification", "final model, seed 1 (noise check)", params=dict(seed=1)),
    "final_model_seed2": final_exp("verification", "final model, seed 2 (noise check)", params=dict(seed=2)),
    "test_shuffled_labels": final_exp("testing", "final features, TRAINING labels randomly permuted (must collapse "
                                      "to chance; Codex's check)", threshold_prior=None, suggested_by="Codex",
                                      extra_features=lambda d: d.assign(label=np.where(
                                          d["split"] == "train",
                                          np.random.default_rng(0).permutation(d["label"].to_numpy()), d["label"]))),
    "final_model_refit": final_exp("modeling", "final model refit on train + Jan-Jun 2021 before scoring test "
                                   "(Claude's top suggestion)", refit=True, suggested_by="Claude"),
})


def feature_list(exp: Exp, df: pd.DataFrame) -> list[str]:
    if exp.features is None:
        return candidate_features(df)
    return exp.features(df) if callable(exp.features) else list(exp.features)


def append_row(row: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    new = not EXP_CSV.exists()
    with EXP_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if not new and EXP_CSV.read_text(encoding="utf-8").split("\n", 1)[0].strip().split(",") != list(row):
            raise ValueError(f"{EXP_CSV} has different columns; appending would misalign it")
        if new:
            w.writeheader()
        w.writerow(row)


def run(names: list[str]) -> None:
    raw = load_raw(DATA)
    integ_cache: dict[tuple, dict] = {}
    cache: dict[tuple, pd.DataFrame] = {}
    for name in names:
        exp = EXPERIMENTS[name]
        ikey = tuple(sorted(exp.integ.items()))
        if ikey not in integ_cache:
            integ_cache.clear()
            integ_cache[ikey] = integrate(raw, **exp.integ)
        key = (ikey, exp.clean, exp.transform, exp.lag, exp.dest_date)
        if key not in cache:
            cache.clear()
            gc.collect()
            cache[key] = build_frame(integ_cache[ikey], raw["eval_ids"], exp.clean, exp.transform,
                                     weather_lag_days=exp.lag, dest_date=exp.dest_date)
        df = cache[key]
        if exp.extra_features is not None:
            df = exp.extra_features(df)
        if exp.train_filter is not None:
            keep = (df["split"].to_numpy() != "train") | exp.train_filter(df)
            df = df[keep]
        feats = feature_list(exp, df)
        log(f"{name}: {len(feats)} features, {int((df['split'] == 'train').sum()):,} training rows")
        r = fit_eval(df, feats, params=exp.params or None, threshold_prior=exp.threshold_prior,
                     refit_with_valid=exp.refit, allow_leakage=exp.allow_leakage)
        log(f"{name}: valid F1 {r['valid_f1']:.4f}  test F1 {r['test_f1']:.4f}  test AUC {r['test_auc']:.4f}  "
            f"({r['best_iteration']} trees, {r['seconds']}s)")
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"bts_flight_id": r["test_ids"], "y": r["test_y"].astype(np.int8), "p": r["test_p"],
                      "yhat": (r["test_p"] >= r["threshold"]).astype(np.int8)}).to_parquet(PRED_DIR / f"{name}.parquet")
        pd.DataFrame({"bts_flight_id": r["valid_ids"], "y": r["valid_y"].astype(np.int8), "p": r["valid_p"]}
                     ).to_parquet(PRED_DIR / f"{name}.valid.parquet")
        r["booster"].save_model(str(PRED_DIR / f"{name}.lgb.txt"))
        append_row(dict(experiment=name, stage=exp.stage, description=exp.description, suggested_by=exp.suggested_by,
                        valid_f1=round(r["valid_f1"], 5), test_f1=round(r["test_f1"], 5),
                        valid_auc=round(r["valid_auc"], 5), test_auc=round(r["test_auc"], 5),
                        threshold=round(r["threshold"], 5), trees=r["best_iteration"], n_train=r["n_train"],
                        n_features=r["n_features"], features=" ".join(feats), seconds=r["seconds"],
                        run_at=datetime.now().isoformat(timespec="seconds")))
        del r
        gc.collect()


TABLE_ROWS = [("Cleaning", "final_clean"), ("Transformation", "final_transform"), ("Feature selection", "final_select")]
BASELINE = "final_baseline"


def table() -> None:
    """Improvement table: each cumulative step vs the baseline, same test flights, paired bootstrap CI.

    Two versions, because the threshold rule alone moves F1 a lot. Within each version the baseline and
    the step use the SAME rule, so the delta measures the data preparation and not the threshold."""
    prior = FINAL["threshold_prior"]
    base = pd.read_parquet(PRED_DIR / f"{BASELINE}.parquet").set_index("bts_flight_id")
    y = base["y"].to_numpy()

    def labels(name: str, rule: str) -> np.ndarray:
        te = pd.read_parquet(PRED_DIR / f"{name}.parquet").set_index("bts_flight_id").loc[base.index]
        va = pd.read_parquet(PRED_DIR / f"{name}.valid.parquet")
        assert (te["y"].to_numpy() == y).all(), "test labels differ between experiments"
        yv, pv = va["y"].to_numpy(), va["p"].to_numpy()
        thr = tune_threshold(yv, pv) if rule == "plain" else reweighted_threshold(yv, pv, prior)
        return (te["p"].to_numpy() >= thr).astype(int)

    auc = {n: roc_auc_score(y, pd.read_parquet(PRED_DIR / f"{n}.parquet").set_index("bts_flight_id").loc[base.index, "p"])
           for n in [BASELINE] + [n for _, n in TABLE_ROWS]}
    blocks = {}
    for rule in ("plain", "reweighted"):
        b0 = labels(BASELINE, rule)
        blocks[rule] = []
        for label, name in TABLE_ROWS:
            b = bootstrap_f1(y, labels(name, rule), base=b0)
            blocks[rule].append({"Threshold rule": rule, "Data preparation step": label,
                                 "Baseline score": b["f1"] - b["delta"], "New score": b["f1"],
                                 "Delta (New - Baseline)": b["delta"],
                                 "95% CI of delta": f"[{b['delta_lo']:+.4f}, {b['delta_hi']:+.4f}]",
                                 "ROC-AUC": auc[name]})
    pd.DataFrame(blocks["plain"] + blocks["reweighted"]).round(5).to_csv(RESULTS / "improvement_table.csv", index=False)
    fmt = {"Baseline score": ".4f", "New score": ".4f", "Delta (New - Baseline)": "+.4f", "ROC-AUC": ".4f"}
    cols = [c for c in blocks["plain"][0] if c != "Threshold rule"]
    plain, rew = blocks["plain"], blocks["reweighted"]
    text = ("# Improvement over the baseline\n\nMain metric: **F1 of the delayed class** (binary) on the fixed test set "
            f"(Jul-Dec 2021, {len(base):,} flights). Each step is cumulative and fully retrained with the same LightGBM "
            "settings; the baseline is the integrated raw data (pre-departure columns only) before any preparation. "
            f"Baseline ROC-AUC: {auc[BASELINE]:.4f}. CI: paired Poisson bootstrap (300 resamples) of the test flights.\n\n"
            "## 1. Threshold tuned on validation (used during the stages)\n\n" + md_table(plain, cols, fmt)
            + f"\n## 2. Final threshold rule (decision D03-1), applied to every row\n\nThe threshold is tuned on validation "
            f"reweighted to the 2018-2019 delay rate ({prior:.1%}). The last row is the **final model**.\n\n"
            + md_table(rew, cols, fmt)
            + "\n## How to read this\n\n"
            f"- **The threshold rule moves F1 more than the data preparation.** It lifts the baseline itself from "
            f"{plain[0]['Baseline score']:.4f} to {rew[0]['Baseline score']:.4f}. Comparing the final model "
            f"({rew[-1]['New score']:.4f}) with the baseline under the old rule ({plain[0]['Baseline score']:.4f}) would "
            "mix the two effects, so do not quote that difference as the gain from data preparation.\n"
            f"- **Like for like, data preparation adds {plain[-1]['Delta (New - Baseline)']:+.4f} F1 (table 1) or "
            f"{rew[-1]['Delta (New - Baseline)']:+.4f} F1 (table 2)**, and ROC-AUC rises from {auc[BASELINE]:.4f} to "
            f"{auc[TABLE_ROWS[-1][1]]:.4f}.\n"
            "- **The CIs cover the sampling of test flights only, not training randomness.** Retraining the final model with "
            "two other seeds moved test F1 by up to 0.005, which is as large as several of these deltas. ROC-AUC moved by "
            "less than 0.001, so it is the more reliable evidence of improvement.\n")
    (RESULTS / "improvement_table.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.list:
        for n, e in EXPERIMENTS.items():
            print(f"{n:28s} {e.stage:18s} {e.description}")
        return
    if a.names:
        unknown = [n for n in a.names if n not in EXPERIMENTS]
        if unknown:
            sys.exit(f"unknown experiments: {unknown}")
        run(a.names)
    if a.table:
        table()


if __name__ == "__main__":
    main()

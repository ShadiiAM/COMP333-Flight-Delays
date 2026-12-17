"""Train and evaluate the flight-delay classifier.

Reads flight_features from data/processed/flights.duckdb (read-only) and:
  * splits by time: train 2018-2019, validation 2021 H1, test 2021 H2,
    2020 (COVID-19) evaluated separately as a stress test;
  * fits baselines (base rate, historical rate), logistic regression,
    LightGBM (main model, small grid + early stopping) and XGBoost;
  * runs the key ablation: LightGBM with schedule-only vs schedule + weather;
  * tunes the decision threshold on validation (max F1), reports test metrics;
  * writes models/, report/model/model_results.md, figures/model_*.png and
    app/data/eval.json.

Usage:  uv run python scripts/train_model.py
"""

from __future__ import annotations

import json
import platform
import time
from datetime import date

import duckdb
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from feature_engine.imputation import MeanMedianImputer
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from flightdelay.features import (CATEGORICAL, DB_PATH, FEATURE_SETS, MODEL_DIR, ROOT, TARGET, load_features,
                                  to_model_frame)
from flightdelay.model import FACTOR_GROUPS, META_FILE, MODEL_FILE, DelayModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
REPORT_DIR = ROOT / "report" / "model"
FIG_DIR = ROOT / "figures"
APP_DATA = ROOT / "app" / "data"

# Same palette as the app (app/theme.py): zinc neutrals + one burnt-orange accent.
ACCENT, ACCENT_SOFT, INK, MUTED, GRID = "#C2541E", "#E9A47E", "#27272A", "#A1A1AA", "#E4E4E7"

LGB_BASE = dict(objective="binary", metric="auc", learning_rate=0.08, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, cat_smooth=10, max_cat_to_onehot=4, verbose=-1, seed=SEED,
                num_threads=0)
LGB_GRID = [dict(num_leaves=63, min_child_samples=200), dict(num_leaves=255, min_child_samples=200),
            dict(num_leaves=255, min_child_samples=1000)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- evaluation helpers

def tune_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 for the delayed class (chosen on validation only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)[:-1]
    return float(thr[np.argmax(f1)])


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = p >= thr
    return dict(n=int(len(y)), prevalence=float(y.mean()),
                roc_auc=float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
                pr_auc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)),
                precision=float(precision_score(y, yhat, zero_division=0)),
                recall=float(recall_score(y, yhat, zero_division=0)), f1=float(f1_score(y, yhat, zero_division=0)))


def md_table(rows: list[dict], cols: list[str], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(format(r[c], fmt.get(c, "")) if not isinstance(r[c], str) else r[c]
                                     for c in cols) + " |")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- models

def historical_rate(train: pd.DataFrame, other: pd.DataFrame, k: float = 50.0) -> np.ndarray:
    """Delay rate per (origin, month, departure hour) in train, shrunk towards the airport rate."""
    y = train[TARGET].astype(float)
    airport = y.groupby(train["origin_airport"]).mean()
    cell = train.assign(y=y).groupby(["origin_airport", "month", "crs_dep_hour"])["y"].agg(["sum", "count"])
    prior = airport.reindex(cell.index.get_level_values(0)).to_numpy()
    cell["rate"] = (cell["sum"] + k * prior) / (cell["count"] + k)
    keys = pd.MultiIndex.from_frame(other[["origin_airport", "month", "crs_dep_hour"]])
    rate = cell["rate"].reindex(keys).to_numpy()
    return np.where(np.isnan(rate), y.mean(), rate)


def logistic_regression(train_x: pd.DataFrame, train_y: np.ndarray) -> Pipeline:
    numeric = [c for c in train_x.columns if c not in CATEGORICAL]
    pipe = Pipeline([
        ("impute", MeanMedianImputer(imputation_method="median", variables=numeric)),
        ("encode", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=1000), CATEGORICAL),
            ("num", StandardScaler(), numeric)])),
        ("clf", LogisticRegression(max_iter=300)),
    ])
    return pipe.fit(train_x, train_y)


def train_lgbm(xtr, ytr, xva, yva, params: dict) -> lgb.Booster:
    dtr = lgb.Dataset(xtr, label=ytr, free_raw_data=False)
    dva = lgb.Dataset(xva, label=yva, reference=dtr)
    return lgb.train({**LGB_BASE, **params}, dtr, num_boost_round=4000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


# ---------------------------------------------------------------- figures

def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main() -> None:
    t0 = time.time()
    for d in (MODEL_DIR, REPORT_DIR, FIG_DIR, APP_DATA):
        d.mkdir(parents=True, exist_ok=True)

    log("loading flight_features")
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = load_features(con)
    splits = {
        "train": df[df["year"].isin([2018, 2019])],
        "valid": df[(df["year"] == 2021) & (df["month"] <= 6)],
        "test": df[(df["year"] == 2021) & (df["month"] >= 7)],
        "covid_2020": df[df["year"] == 2020],
    }
    for k, v in splits.items():
        log(f"  {k:11s} {len(v):>10,} flights, {100 * v[TARGET].mean():.1f}% delayed")

    full = FEATURE_SETS["schedule_weather"]
    categories = {c: sorted(splits["train"][c].dropna().unique().tolist()) for c in CATEGORICAL}
    X = {k: to_model_frame(v, full, categories) for k, v in splits.items()}
    Y = {k: v[TARGET].to_numpy(dtype=int) for k, v in splits.items()}

    preds: dict[str, dict[str, np.ndarray]] = {}   # model -> split -> probabilities
    thresholds: dict[str, float] = {}

    def register(name: str, p_by_split: dict[str, np.ndarray]) -> None:
        preds[name] = p_by_split
        thresholds[name] = tune_threshold(Y["valid"], p_by_split["valid"])
        m = metrics(Y["test"], p_by_split["test"], thresholds[name])
        log(f"  {name:32s} test ROC-AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  F1 {m['f1']:.4f}")

    eval_splits = ("valid", "test", "covid_2020")

    log("baselines")
    rate = Y["train"].mean()
    register("Base rate (always the average)", {k: np.full(len(Y[k]), rate) for k in eval_splits})
    register("Historical rate (airport, month, hour)",
             {k: historical_rate(splits["train"], splits[k]) for k in eval_splits})

    log("logistic regression (1,000,000-row random sample of train)")
    sample = X["train"].sample(n=1_000_000, random_state=SEED)
    lr = logistic_regression(sample, Y["train"][X["train"].index.get_indexer(sample.index)])
    register("Logistic regression", {k: lr.predict_proba(X[k])[:, 1] for k in eval_splits})

    log("LightGBM grid (schedule + weather), early stopping on validation")
    best, best_auc, grid_rows = None, -1.0, []
    for params in LGB_GRID:
        booster = train_lgbm(X["train"], Y["train"], X["valid"], Y["valid"], params)
        auc = booster.best_score["valid_0"]["auc"]
        grid_rows.append({**params, "best_iteration": booster.best_iteration, "valid_roc_auc": auc})
        log(f"  {params} -> {booster.best_iteration} trees, valid AUC {auc:.4f}")
        if auc > best_auc:
            best, best_auc, best_params = booster, auc, params
    register("LightGBM (schedule + weather)", {k: best.predict(X[k]) for k in eval_splits})

    log("ablation: LightGBM with schedule features only")
    sched = FEATURE_SETS["schedule"]
    sched_model = train_lgbm(X["train"][sched], Y["train"], X["valid"][sched], Y["valid"], best_params)
    register("LightGBM (schedule only)", {k: sched_model.predict(X[k][sched]) for k in eval_splits})

    log("XGBoost (schedule + weather)")
    xgbc = xgb.XGBClassifier(tree_method="hist", enable_categorical=True, max_cat_to_onehot=4, max_depth=8,
                             learning_rate=0.08, n_estimators=4000, subsample=0.8, colsample_bytree=0.8,
                             early_stopping_rounds=100, eval_metric="auc", random_state=SEED, n_jobs=-1)
    xgbc.fit(X["train"], Y["train"], eval_set=[(X["valid"], Y["valid"])], verbose=False)
    register("XGBoost (schedule + weather)", {k: xgbc.predict_proba(X[k])[:, 1] for k in eval_splits})

    main_name = "LightGBM (schedule + weather)"
    thr = thresholds[main_name]

    # ------------------------------------------------ results tables
    results = []
    for name in preds:
        for split in ("test", "covid_2020"):
            results.append({"model": name, "split": split, **metrics(Y[split], preds[name][split], thresholds[name])})

    test = splits["test"]
    bad = ((test["origin_prcp_mm"] >= 10) | (test["origin_snow_depth_mm"] > 0)).to_numpy()
    ablation = []
    for subset, mask in (("all test flights", np.ones(len(test), bool)),
                         ("bad-weather days (>= 10 mm precipitation or snow on the ground)", bad),
                         ("other days", ~bad)):
        row = {"subset": subset, "flights": int(mask.sum()), "pct_delayed": float(Y["test"][mask].mean())}
        for label, name in (("schedule_only", "LightGBM (schedule only)"), ("with_weather", main_name)):
            p = preds[name]["test"][mask]
            row[f"{label}_roc_auc"] = float(roc_auc_score(Y["test"][mask], p))
            row[f"{label}_pr_auc"] = float(average_precision_score(Y["test"][mask], p))
        row["gain_roc_auc"] = row["with_weather_roc_auc"] - row["schedule_only_roc_auc"]
        ablation.append(row)
        log(f"  ablation {subset[:20]:20s}: {row['schedule_only_roc_auc']:.4f} -> {row['with_weather_roc_auc']:.4f}")

    p_main = preds[main_name]["test"]
    per_airport = []
    for ap, idx in test.groupby("origin_airport", observed=True).indices.items():
        per_airport.append({"origin_airport": ap, "flights": len(idx), "pct_delayed": float(Y["test"][idx].mean()),
                            "roc_auc": float(roc_auc_score(Y["test"][idx], p_main[idx]))})
    per_airport.sort(key=lambda r: -r["flights"])

    # ------------------------------------------------ explanations (exact SHAP on a sample)
    log("feature importance (mean |SHAP| on 200,000 test flights)")
    shap_idx = np.random.default_rng(SEED).choice(len(test), size=min(200_000, len(test)), replace=False)
    contrib = best.predict(X["test"].iloc[shap_idx], pred_contrib=True)[:, :-1]
    shap_feat = pd.Series(np.abs(contrib).mean(axis=0), index=full)
    shap_group = shap_feat.groupby(pd.Series({f: FACTOR_GROUPS[f] for f in full})).sum().sort_values(ascending=False)
    gain = pd.Series(best.feature_importance("gain"), index=full).sort_values(ascending=False)

    # ------------------------------------------------ save model + metadata
    best.save_model(str(MODEL_DIR / MODEL_FILE), num_iteration=best.best_iteration)
    sample_rows = splits["test"].sample(n=5, random_state=SEED)
    meta = {
        "created": date.today().isoformat(),
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__},
        "split": {"train": "2018-01-01..2019-12-31", "valid": "2021-01-01..2021-06-30",
                  "test": "2021-07-01..2021-12-31", "stress": "2020"},
        "features": full, "categories": categories, "threshold": thr, "params": {**LGB_BASE, **best_params},
        "best_iteration": best.best_iteration, "grid": grid_rows,
        "test_metrics": metrics(Y["test"], p_main, thr),
        "sample_predictions": [
            {"flight_id": int(r["flight_id"]),
             "features": {c: (None if pd.isna(r[c]) else (r[c] if isinstance(r[c], str) else float(r[c]))) for c in full},
             "probability": float(best.predict(to_model_frame(pd.DataFrame([r]), full, categories))[0])}
            for _, r in sample_rows.iterrows()],
    }
    (MODEL_DIR / META_FILE).write_text(json.dumps(meta, indent=2))
    reloaded = DelayModel(MODEL_DIR)
    assert np.allclose(reloaded.predict_proba(test.iloc[:1000]), p_main[:1000]), "saved model differs from trained"
    log(f"saved {MODEL_FILE} ({(MODEL_DIR / MODEL_FILE).stat().st_size / 1e6:.1f} MB) and {META_FILE}")

    # ------------------------------------------------ figures
    curves = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, colour, width in (("Logistic regression", MUTED, 1.2), ("LightGBM (schedule only)", ACCENT_SOFT, 1.6),
                                (main_name, ACCENT, 2.2)):
        p = preds[name]["test"]
        fpr, tpr, _ = roc_curve(Y["test"], p)
        prec, rec, _ = precision_recall_curve(Y["test"], p)
        ax1.plot(fpr, tpr, color=colour, lw=width, label=f"{name}  {roc_auc_score(Y['test'], p):.3f}")
        ax2.plot(rec, prec, color=colour, lw=width, label=f"{name}  {average_precision_score(Y['test'], p):.3f}")
        step_r, step_p = max(1, len(fpr) // 300), max(1, len(rec) // 300)
        curves[name] = {"fpr": fpr[::step_r].round(4).tolist(), "tpr": tpr[::step_r].round(4).tolist(),
                        "recall": rec[::step_p].round(4).tolist(), "precision": prec[::step_p].round(4).tolist()}
    ax1.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax2.axhline(Y["test"].mean(), color=GRID, lw=1, ls="--")
    style(ax1, "ROC curve (test, Jul-Dec 2021)"); ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    style(ax2, "Precision-recall curve"); ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax1.legend(frameon=False, fontsize=8, loc="lower right"); ax2.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "model_roc_pr.png")

    frac_pos, mean_pred = calibration_curve(Y["test"], p_main, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.plot(mean_pred, frac_pos, color=ACCENT, lw=2, marker="o", ms=4)
    style(ax, "Calibration (test)"); ax.set_xlabel("Predicted delay probability"); ax.set_ylabel("Observed delay rate")
    save(fig, "model_calibration.png")

    weather_groups = {g for f, g in FACTOR_GROUPS.items() if f.startswith(("origin_", "dest_"))}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    order = shap_group.sort_values()
    ax.barh(order.index, order.values, color=[ACCENT if g in weather_groups else MUTED for g in order.index])
    style(ax, "What drives the predictions (mean |SHAP|, log-odds; weather in orange)")
    ax.set_xlabel("Mean absolute contribution")
    save(fig, "model_importance.png")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = ["All test flights", "Bad-weather days", "Other days"]
    xs = np.arange(len(labels))
    ax.bar(xs - 0.18, [r["schedule_only_roc_auc"] for r in ablation], 0.36, color=MUTED, label="Schedule only")
    ax.bar(xs + 0.18, [r["with_weather_roc_auc"] for r in ablation], 0.36, color=ACCENT, label="Schedule + weather")
    ax.set_xticks(xs, labels)
    lo = min(r["schedule_only_roc_auc"] for r in ablation)
    ax.set_ylim(max(0.5, lo - 0.05), min(1.0, max(r["with_weather_roc_auc"] for r in ablation) + 0.03))
    style(ax, "What weather adds (ROC-AUC, LightGBM, test)"); ax.legend(frameon=False, fontsize=8)
    save(fig, "model_weather_ablation.png")

    # ------------------------------------------------ app evaluation file
    eval_json = {
        "threshold": thr, "metrics": results, "ablation": ablation, "per_airport": per_airport, "curves": curves,
        "calibration": {"predicted": mean_pred.round(4).tolist(), "observed": frac_pos.round(4).tolist()},
        "importance": {k: float(v) for k, v in shap_group.items()},
        "weather_factors": sorted(weather_groups), "split": meta["split"],
    }
    (APP_DATA / "eval.json").write_text(json.dumps(eval_json, indent=2))

    # ------------------------------------------------ markdown report
    fmt = {k: ".4f" for k in ("roc_auc", "pr_auc", "brier", "precision", "recall", "f1", "prevalence")}
    fmt["n"] = ","
    test_rows = [r for r in results if r["split"] == "test"]
    covid_rows = [r for r in results if r["split"] == "covid_2020"]
    abl_fmt = {k: ".4f" for k in ablation[0] if k.endswith(("auc", "delayed"))} | {"flights": ","}
    md = [
        "# Model results\n",
        f"Generated by `scripts/train_model.py` on {date.today().isoformat()}.\n",
        "**Split by time:** train 2018-2019 · validation Jan-Jun 2021 (early stopping, model selection, threshold) · "
        "test Jul-Dec 2021 (reported) · 2020 evaluated separately (COVID-19).\n",
        "## Test set (Jul-Dec 2021)\n",
        f"Precision / recall / F1 for the *delayed* class use each model's threshold tuned on validation "
        f"(main model: {thr:.3f}).\n",
        md_table(test_rows, ["model", "n", "prevalence", "roc_auc", "pr_auc", "brier", "precision", "recall", "f1"], fmt),
        "## What weather adds (ablation)\n",
        md_table(ablation, list(ablation[0].keys()), abl_fmt),
        "## 2020 stress test (COVID-19 year)\n",
        md_table(covid_rows, ["model", "n", "prevalence", "roc_auc", "pr_auc", "brier", "f1"], fmt),
        "## LightGBM model selection (validation)\n",
        md_table(grid_rows, list(grid_rows[0].keys()), {"valid_roc_auc": ".4f"}),
        "## Main model by departure airport (test)\n",
        md_table(per_airport, ["origin_airport", "flights", "pct_delayed", "roc_auc"],
                 {"flights": ",", "pct_delayed": ".4f", "roc_auc": ".4f"}),
        "## Feature importance\n",
        md_table([{"factor": k, "mean_abs_shap": v} for k, v in shap_group.items()], ["factor", "mean_abs_shap"],
                 {"mean_abs_shap": ".4f"}),
        "Top features by LightGBM gain: " + ", ".join(f"`{f}`" for f in gain.index[:10]) + ".\n",
        "## Limitations\n",
        "- Weather is **daily**: a day's totals include hours after the flight left. In real use these values "
        "would come from a forecast, so results are an upper bound for what daily weather can explain.\n"
        "- Most delays have operational causes (late aircraft, carrier, air-traffic system) that are not in the data.\n"
        "- 2020 is atypical (COVID-19): far fewer flights and delays.\n"
        "- Destination weather exists only when the destination is one of the 18 scoped airports.\n",
        "Figures: `figures/model_roc_pr.png`, `figures/model_calibration.png`, `figures/model_importance.png`, "
        "`figures/model_weather_ablation.png`.\n",
    ]
    (REPORT_DIR / "model_results.md").write_text("\n".join(md))
    log(f"done in {(time.time() - t0) / 60:.1f} min -> report/model/model_results.md")


if __name__ == "__main__":
    main()

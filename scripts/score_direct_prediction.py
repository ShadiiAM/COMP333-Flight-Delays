"""Score direct LLM predictions against the trained pipeline on the SAME 2,000 test flights (brief section 3).

Reads the LLM answers in prompts/direct_prediction/<llm>/<run>_batch_*.md (CSV lines `id,delayed,probability`),
the labels in data/llm/test_labels.csv, and the saved test predictions of the baseline and final models
(data/experiments/<name>.parquet, written by run_stage_experiments.py). Writes results/direct_prediction.{md,csv}.

Usage: uv run --no-sync python scripts/score_direct_prediction.py --final <experiment name>
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from flightdelay.evaluation import bootstrap_f1, f1_from_labels, md_table, reweighted_threshold
from flightdelay.features import ROOT
from flightdelay.pipeline import FINAL

PROMPTS = ROOT / "prompts" / "direct_prediction"
LINE = re.compile(r"^\s*(\d+)\s*,\s*([01])\s*,\s*([0-9.]+)\s*$")


def parse_llm(llm: str, run: str) -> pd.DataFrame | None:
    pred_file = PROMPTS / llm / f"{run}_files" / "predictions.csv"   # code-allowed runs write a file
    if pred_file.exists():
        df = pd.read_csv(pred_file).rename(columns={"delayed": "yhat", "probability": "p"})
        return df[["id", "yhat", "p"]].astype({"id": int, "yhat": int, "p": float})
    files = sorted((PROMPTS / llm).glob(f"{run}_batch_*.md")) or sorted((PROMPTS / llm).glob(f"{run}.md"))
    files = [f for f in files if not f.name.endswith(".prompt_sent.md")]
    if not files:
        return None
    rows = [m.groups() for f in files for line in f.read_text(encoding="utf-8").splitlines() if (m := LINE.match(line))]
    df = pd.DataFrame(rows, columns=["id", "yhat", "p"]).astype({"id": int, "yhat": int, "p": float})
    assert df["id"].is_unique, f"{llm}/{run}: duplicate ids"
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True, help="experiment name of the final pipeline")
    ap.add_argument("--baseline", default="baseline")
    a = ap.parse_args()

    labels = pd.read_csv(ROOT / "data" / "llm" / "test_labels.csv")
    y = labels["label"].to_numpy()
    preds: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for name, exp in (("Baseline model (raw data)", a.baseline), ("Final pipeline model", a.final)):
        e = pd.read_parquet(ROOT / "data" / "experiments" / f"{exp}.parquet").set_index("bts_flight_id")
        sub = e.loc[labels["bts_flight_id"]]
        assert (sub["y"].to_numpy() == y).all(), "labels differ"
        preds[name] = (sub["yhat"].to_numpy(), sub["p"].to_numpy())
        if exp == a.baseline:   # same threshold rule as the final model, for a like-for-like comparison
            va = pd.read_parquet(ROOT / "data" / "experiments" / f"{exp}.valid.parquet")
            thr = reweighted_threshold(va["y"].to_numpy(), va["p"].to_numpy(), FINAL["threshold_prior"])
            preds["Baseline model, final threshold rule"] = ((sub["p"] >= thr).to_numpy().astype(int), sub["p"].to_numpy())
            full_same_rule = f1_from_labels(e["y"].to_numpy(), (e["p"] >= thr).to_numpy())
    preds["Always 'delayed'"] = (np.ones(len(y), dtype=int), None)
    runs = [("Claude Opus 5.5, no code", "claude", "nocode"), ("Codex gpt-6.1-sol, no code", "codex", "nocode"),
            ("Claude Opus 5.5, no code, dates hidden", "claude", "anon"),
            ("Codex gpt-6.1-sol, no code, dates hidden", "codex", "anon"),
            ("Claude Opus 5.5, code allowed", "claude", "code"), ("Codex gpt-6.1-sol, code allowed", "codex", "code")]
    for name, llm, run in runs:
        d = parse_llm(llm, run)
        if d is None:
            continue
        d = labels[["id"]].merge(d, on="id", how="left")
        missing = int(d["yhat"].isna().sum())
        assert missing == 0, f"{name}: {missing} test flights without a prediction"
        preds[name] = (d["yhat"].to_numpy(dtype=int), d["p"].to_numpy())

    llm_cols = {name: yhat for name, (yhat, _) in preds.items() if "Opus" in name or "Codex" in name}
    pd.DataFrame({"id": labels["id"], **llm_cols}).to_csv(ROOT / "data" / "llm" / "llm_predictions.csv", index=False)
    final_yhat = preds["Final pipeline model"][0]
    rows = []
    for name, (yhat, p) in preds.items():
        b = bootstrap_f1(y, yhat, base=final_yhat if name != "Final pipeline model" else None, n_boot=2000)
        rows.append({"Predictor": name, "F1": b["f1"], "95% CI": f"[{b['f1_lo']:.3f}, {b['f1_hi']:.3f}]",
                     "Predicted delayed": int(yhat.sum()),
                     "Precision": float(((yhat == 1) & (y == 1)).sum() / max(yhat.sum(), 1)),
                     "Recall": float(((yhat == 1) & (y == 1)).sum() / max(y.sum(), 1)),
                     "ROC-AUC": float(roc_auc_score(y, p)) if p is not None and len(np.unique(p)) > 1 else float("nan"),
                     "F1 minus final model": "-" if name == "Final pipeline model" else
                     f"{b['delta']:+.3f} [{b['delta_lo']:+.3f}, {b['delta_hi']:+.3f}]"})
    first = labels["id"].to_numpy() <= 500
    sub_rows = [{"Predictor": n, "F1 (first 500)": f1_from_labels(y[first], yh[first])} for n, (yh, _) in preds.items()]
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "direct_prediction.csv", index=False)
    exps = pd.read_csv(ROOT / "results" / "experiments.csv").drop_duplicates("experiment", keep="last").set_index("experiment")
    fmt = {"F1": ".3f", "Precision": ".3f", "Recall": ".3f", "ROC-AUC": ".3f"}
    text = (f"# Trained pipeline vs direct LLM prediction\n\nSame {len(y)} test flights (random sample of Jul-Dec 2021, "
            f"{y.sum()} delayed = {y.mean():.1%}), same metric (F1 of the delayed class). The models use a threshold "
            "tuned on validation; the LLMs output 0/1 directly. CI: bootstrap over these flights (2,000 resamples); "
            "the last column is the paired difference to the final model.\n\n" + md_table(rows, list(rows[0]), fmt)
            + "\n## The first 500 flights alone (the original, smaller sample)\n\n"
            + md_table(sub_rows, ["Predictor", "F1 (first 500)"], {"F1 (first 500)": ".3f"})
            + f"\nFor reference, on the full test set (821,188 flights): baseline model F1 "
            f"{exps.loc[a.baseline, 'test_f1']:.4f} ({full_same_rule:.4f} with the final model's threshold rule), final model F1 {exps.loc[a.final, 'test_f1']:.4f}.\n")
    (ROOT / "results" / "direct_prediction.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

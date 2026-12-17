"""Re-score saved experiments with the agreed threshold rule (decision D03-1), without retraining.

For every experiment whose validation predictions were saved (data/experiments/<name>.valid.parquet):
  * thr_valid : threshold maximising F1 on validation (the rule used during the stages)
  * thr_prior : threshold maximising F1 on validation REWEIGHTED to the 2018-19 training delay rate (18.2 %),
                i.e. a label-shift correction; the rate comes from training data, not from test
and the test F1 at each, plus threshold-free scores (validation PR-AUC, test ROC-AUC), which are more stable
for comparing models. Writes results/threshold_rules.csv.

Usage: uv run --no-sync python scripts/posthoc_threshold.py
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from flightdelay.evaluation import f1_from_labels, prior_weights, tune_threshold
from flightdelay.features import ROOT
from flightdelay.pipeline import FINAL

PRED = ROOT / "data" / "experiments"
PRIOR = FINAL["threshold_prior"]


def rescore(name: str) -> dict:
    va = pd.read_parquet(PRED / f"{name}.valid.parquet")
    te = pd.read_parquet(PRED / f"{name}.parquet")
    yv, pv, yt, pt = va["y"].to_numpy(), va["p"].to_numpy(), te["y"].to_numpy(), te["p"].to_numpy()
    w = prior_weights(yv, PRIOR)
    t1, t2 = tune_threshold(yv, pv), tune_threshold(yv, pv, sample_weight=w)
    return dict(experiment=name, valid_pr_auc=average_precision_score(yv, pv), valid_f1=f1_from_labels(yv, pv >= t1),
                thr_valid=t1, test_f1_thr_valid=f1_from_labels(yt, pt >= t1),
                thr_prior=t2, valid_f1_reweighted=f1_from_labels(yv, pv >= t2, w),
                test_f1_thr_prior=f1_from_labels(yt, pt >= t2), test_roc_auc=roc_auc_score(yt, pt),
                test_flagged_share=float((pt >= t2).mean()))


def main() -> None:
    names = sorted(p.name[: -len(".valid.parquet")] for p in PRED.glob("*.valid.parquet"))
    out = pd.DataFrame([rescore(n) for n in names]).round(4)
    out.to_csv(ROOT / "results" / "threshold_rules.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

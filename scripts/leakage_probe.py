"""Univariate leakage probe: how well does each baseline input column ALONE separate delayed flights?

A post-departure column (actual times, delays, cancellation status) typically gives ROC-AUC far above 0.75;
schedule and weather columns stay near 0.5-0.6. Numeric columns: AUC of the raw value (folded so that
AUC >= 0.5). Categorical columns: AUC of the level's delay rate, estimated on one half of a training sample and
scored on the other half. The leaked column DepDelay is added as a positive control.
Writes results/leakage_probe.csv.

Usage: uv run --no-sync python scripts/leakage_probe.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from flightdelay.features import ROOT
from flightdelay.pipeline import build_frame, candidate_features, integrate, load_raw

raw = load_raw(ROOT / "data" / "colab")
df = build_frame(integrate(raw, weather_airports="all"), raw["eval_ids"])
train = df[df["split"] == "train"].sample(400_000, random_state=0)
a, b = train.iloc[:200_000], train.iloc[200_000:]
rows = []
for c in candidate_features(df) + ["DepDelay"]:
    if a[c].dtype.name in ("category", "object"):
        rate = a.groupby(a[c].astype(str))["label"].mean()
        score = b[c].astype(str).map(rate).fillna(a["label"].mean()).to_numpy()
        kind = "categorical (half-sample delay rate)"
    else:
        score = pd.to_numeric(b[c], errors="coerce").fillna(-1e9).to_numpy()
        kind = "numeric (raw value)"
    auc = roc_auc_score(b["label"], score) if len(np.unique(score)) > 1 else 0.5
    rows.append(dict(column=c, kind=kind, auc=round(max(auc, 1 - auc), 4)))
out = pd.DataFrame(rows).sort_values("auc", ascending=False)
out["flag"] = np.where(out["auc"] > 0.75, "INVESTIGATE", "")
(ROOT / "results").mkdir(exist_ok=True)
out.to_csv(ROOT / "results" / "leakage_probe.csv", index=False)
print(out.head(12).to_string(index=False))

"""Evaluation helpers shared by train_model.py, the stage experiments and the Colab notebook."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def tune_threshold(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Threshold maximising F1 for the delayed class (chosen on validation only)."""
    prec, rec, thr = precision_recall_curve(y, p, sample_weight=sample_weight)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)[:-1]
    return float(thr[np.argmax(f1)])


def prior_weights(y: np.ndarray, prior: float) -> np.ndarray:
    """Row weights that make the weighted share of delayed flights equal `prior`."""
    pi = y.mean()
    return np.where(y == 1, prior / pi, (1 - prior) / (1 - pi))


def reweighted_threshold(y: np.ndarray, p: np.ndarray, prior: float) -> float:
    """tune_threshold on (y, p) reweighted so that the share of delayed flights equals `prior`."""
    return tune_threshold(y, p, sample_weight=prior_weights(y, prior))


def metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = p >= thr
    return dict(n=int(len(y)), prevalence=float(y.mean()),
                roc_auc=float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
                pr_auc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)),
                precision=float(precision_score(y, yhat, zero_division=0)),
                recall=float(recall_score(y, yhat, zero_division=0)), f1=float(f1_score(y, yhat, zero_division=0)))


def f1_from_labels(y: np.ndarray, yhat: np.ndarray, w: np.ndarray | None = None) -> float:
    """F1 of the positive class, optionally with per-row (bootstrap) weights."""
    y, yhat = np.asarray(y).astype(bool), np.asarray(yhat).astype(bool)
    w = np.ones(len(y)) if w is None else w
    tp = float(np.sum(w[y & yhat]))
    fp = float(np.sum(w[~y & yhat]))
    fn = float(np.sum(w[y & ~yhat]))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0


def bootstrap_f1(y: np.ndarray, yhat: np.ndarray, base: np.ndarray | None = None, n_boot: int = 300,
                 seed: int = 42) -> dict:
    """95 % CI of F1 (Poisson bootstrap). With `base` (another model's labels on the same rows)
    also the CI of the paired difference F1(yhat) - F1(base)."""
    rng = np.random.default_rng(seed)
    f1s, diffs = [], []
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(y)).astype(float)
        a = f1_from_labels(y, yhat, w)
        f1s.append(a)
        if base is not None:
            diffs.append(a - f1_from_labels(y, base, w))
    out = dict(f1=f1_from_labels(y, yhat), f1_lo=float(np.percentile(f1s, 2.5)), f1_hi=float(np.percentile(f1s, 97.5)))
    if base is not None:
        out.update(delta=out["f1"] - f1_from_labels(y, base), delta_lo=float(np.percentile(diffs, 2.5)),
                   delta_hi=float(np.percentile(diffs, 97.5)))
    return out


def md_table(rows: list[dict], cols: list[str], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(format(r[c], fmt.get(c, "")) if not isinstance(r[c], str) else r[c]
                                     for c in cols) + " |")
    return "\n".join(out) + "\n"

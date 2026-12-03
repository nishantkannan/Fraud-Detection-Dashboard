"""Metrics, confidence intervals, threshold sweeps and the cost model."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def confusion_at(y: np.ndarray, p: np.ndarray, amount: np.ndarray, threshold: float) -> dict:
    flag = p >= threshold
    fraud = y == 1
    tp = int((flag & fraud).sum())
    fp = int((flag & ~fraud).sum())
    fn = int((~flag & fraud).sum())
    tn = int((~flag & ~fraud).sum())
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "alerts": tp + fp,
        "amount_caught": float(amount[flag & fraud].sum()),
        "amount_missed": float(amount[~flag & fraud].sum()),
    }


def net_savings(c: dict, review_cost: float = config.REVIEW_COST) -> float:
    """Fraud dollars stopped, minus what it costs to review every alert."""
    return c["amount_caught"] - review_cost * c["alerts"]


def threshold_grid(p: np.ndarray, n: int = 160) -> np.ndarray:
    """Thresholds spaced evenly in log-odds, so the grid is fine where scores are dense
    and still reaches the very confident end where frauds sit."""
    logit = np.linspace(-9, 9, n)
    return 1 / (1 + np.exp(-logit))


def sweep(y, p, amount, thresholds=None) -> list[dict]:
    thresholds = threshold_grid(p) if thresholds is None else thresholds
    return [confusion_at(y, p, amount, t) for t in thresholds]


def best_threshold(y, p, amount, review_cost: float = config.REVIEW_COST) -> dict:
    """Threshold that maximises net savings. Run on the validation period only."""
    rows = sweep(y, p, amount)
    best = max(rows, key=lambda r: (net_savings(r, review_cost), -r["alerts"]))
    return {**best, "net_savings": net_savings(best, review_cost)}


def bootstrap_ci(y, p, amount, threshold, n=config.BOOTSTRAP_SAMPLES, seed=config.SEED) -> dict:
    """Percentile intervals from resampling test transactions with replacement.
    Resamples with no fraud are skipped (they cannot score PR-AUC)."""
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y))
    out = {"pr_auc": [], "roc_auc": [], "recall": [], "precision": [], "amount_caught_share": []}
    for _ in range(n):
        idx = rng.choice(idx_all, size=len(y), replace=True)
        yy, pp, aa = y[idx], p[idx], amount[idx]
        if yy.sum() == 0:
            continue
        out["pr_auc"].append(average_precision_score(yy, pp))
        out["roc_auc"].append(roc_auc_score(yy, pp))
        c = confusion_at(yy, pp, aa, threshold)
        out["recall"].append(c["recall"])
        out["precision"].append(c["precision"])
        total = c["amount_caught"] + c["amount_missed"]
        out["amount_caught_share"].append(c["amount_caught"] / total if total else 0.0)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def thin(points: np.ndarray, max_points: int = 200) -> list[list[float]]:
    """Reduce a curve to at most max_points for the dashboard, keeping the end points."""
    if len(points) <= max_points:
        return np.round(points, 5).tolist()
    idx = np.unique(np.linspace(0, len(points) - 1, max_points).astype(int))
    return np.round(points[idx], 5).tolist()


def curves(y, p) -> dict:
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    # With few frauds, recall moves in steps; keep the best precision at each step so the
    # thinned curve keeps its shape at the high-precision end.
    best: dict[float, float] = {}
    for r, q in zip(rec, prec):
        best[r] = max(best.get(r, 0.0), q)
    pr = np.array(sorted(best.items()))
    return {"pr": thin(pr), "roc": thin(np.column_stack([fpr, tpr]))}


def score_histogram(y, p, bins: int = 40) -> list[dict]:
    """Share of each class in log-odds score bins: shows how cleanly the model separates them."""
    eps = 1e-6
    logit = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps))
    edges = np.linspace(-14, 14, bins + 1)
    logit = np.clip(logit, edges[0], edges[-1] - 1e-9)
    legit, _ = np.histogram(logit[y == 0], edges)
    fraud, _ = np.histogram(logit[y == 1], edges)
    return [
        {
            "lo": float(edges[i]),
            "hi": float(edges[i + 1]),
            "legit": float(legit[i] / max(1, (y == 0).sum())),
            "fraud": float(fraud[i] / max(1, (y == 1).sum())),
            "legit_n": int(legit[i]),
            "fraud_n": int(fraud[i]),
        }
        for i in range(bins)
    ]

"""SHAP explanations: which features drive the model overall, and why one alert fired."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from . import config

LEGIT_SAMPLE = 3000


def _shap_values(model, X: pd.DataFrame, background: pd.DataFrame):
    """Returns (values, base_value) on the log-odds scale for the fraud class."""
    if hasattr(model, "named_steps"):  # logistic regression pipeline
        scaler, lr = model.named_steps["scale"], model.named_steps["model"]
        explainer = shap.LinearExplainer(lr, scaler.transform(background))
        vals = explainer.shap_values(scaler.transform(X))
        return np.asarray(vals), float(np.ravel(explainer.expected_value)[0])
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(X)
    base = np.ravel(explainer.expected_value)
    if isinstance(vals, list):  # older SHAP: one array per class
        return np.asarray(vals[1]), float(base[1])
    vals = np.asarray(vals)
    if vals.ndim == 3:  # (rows, features, classes)
        return vals[:, :, 1], float(base[1])
    return vals, float(base[0])


def _combine(vals: np.ndarray, X: pd.DataFrame, parts: list, name: str):
    cols = list(X.columns)
    keep = [c for c in cols if c not in parts]
    idx = [cols.index(c) for c in keep]
    combined = vals[:, [cols.index(c) for c in parts]].sum(axis=1, keepdims=True)
    hours = (np.degrees(np.arctan2(X[parts[0]], X[parts[1]])) % 360) / 15  # back to 0-24
    X2 = X[keep].assign(**{name: hours.to_numpy()})
    return np.hstack([vals[:, idx], combined]), X2


def summarise(model, X_test: pd.DataFrame, y: np.ndarray, p: np.ndarray, amount: np.ndarray,
              threshold: float, labels: dict) -> dict:
    rng = np.random.default_rng(config.SEED)
    fraud_idx = np.flatnonzero(y == 1)
    legit_idx = rng.choice(np.flatnonzero(y == 0), size=min(LEGIT_SAMPLE, (y == 0).sum()), replace=False)
    idx = np.concatenate([fraud_idx, legit_idx])
    X = X_test.iloc[idx]
    vals, base = _shap_values(model, X, X_test.iloc[legit_idx[:500]])
    # Time of day enters as a sin/cos pair; report it as the one feature a person thinks of.
    # SHAP values are additive, so summing the pair is exact.
    vals, X = _combine(vals, X, ["hour_sin", "hour_cos"], "hour")

    mean_abs = np.abs(vals).mean(axis=0)
    order = np.argsort(-mean_abs)
    global_rows = []
    for j in order[:12]:
        col = X.columns[j]
        x = X[col].to_numpy()
        # Direction: does a higher value push the score towards fraud or away from it?
        corr = np.corrcoef(x, vals[:, j])[0, 1] if np.std(x) > 0 else 0.0
        global_rows.append({
            "feature": col,
            "label": labels.get(col, "Time of day"),
            "mean_abs_shap": float(mean_abs[j]),
            "direction": "varies by hour" if col == "hour" else ("higher is riskier" if corr > 0 else "lower is riskier"),
            "fraud_mean_shap": float(vals[: len(fraud_idx), j].mean()),
            "legit_mean_shap": float(vals[len(fraud_idx):, j].mean()),
        })

    # One worked example: the largest fraud the model caught at the chosen threshold.
    caught = [k for k, i in enumerate(fraud_idx) if p[i] >= threshold]
    k = max(caught, key=lambda k: amount[fraud_idx[k]]) if caught else 0
    row = vals[k]
    top = np.argsort(-np.abs(row))[:7]
    rest = float(row.sum() - row[top].sum())
    example = {
        "amount": float(amount[fraud_idx[k]]),
        "score": float(p[fraud_idx[k]]),
        "base_log_odds": base,
        "final_log_odds": float(base + row.sum()),
        "contributions": [
            {"feature": X.columns[j], "label": labels.get(X.columns[j], "Time of day"), "value": float(X.iloc[k, j]), "shap": float(row[j])}
            for j in top
        ],
        "other": rest,
    }
    return {"sample": {"frauds": int(len(fraud_idx)), "legit": int(len(legit_idx))},
            "global": global_rows, "example": example}

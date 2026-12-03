"""End-to-end run: audit -> chronological split -> model comparison -> cost-based threshold
-> one-time test evaluation -> explanations -> report.

    python -m fraud_detection.train            # full run
    python -m fraud_detection.train --quick    # fewer bootstrap samples, for a smoke test
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config, data, evaluation, explain, figures
from .features import FEATURES, LABELS, build_features
from .models import candidates

# A simpler model wins if it is within this much PR-AUC of the best on validation.
TIE_TOLERANCE = 0.005
# Lowest threshold the dashboard offers; test transactions scoring above it are exported.
POINT_FLOOR = 0.01


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eda(df: pd.DataFrame, train: pd.DataFrame) -> dict:
    y = df[config.TARGET]
    hours = (df["Time"] // 3600).astype(int)
    timeline = (
        df.assign(hour=hours)
        .groupby("hour")[config.TARGET]
        .agg(transactions="size", frauds="sum")
        .reset_index()
    )
    hod = df.assign(h=hours % 24).groupby("h")[config.TARGET].agg(["size", "sum", "mean"]).reset_index()

    bands = [0, 1, 10, 50, 100, 500, 1000, np.inf]
    names = ["Under $1", "$1-10", "$10-50", "$50-100", "$100-500", "$500-1k", "Over $1k"]
    band = pd.cut(df["Amount"], bands, right=False, labels=names)
    by_band = df.assign(band=band).groupby("band", observed=False)[config.TARGET].agg(["size", "sum"])
    amount_bands = [
        {
            "band": name,
            "legit_share": float((by_band.loc[name, "size"] - by_band.loc[name, "sum"]) / (y == 0).sum()),
            "fraud_share": float(by_band.loc[name, "sum"] / y.sum()),
            "fraud_rate": float(by_band.loc[name, "sum"] / max(1, by_band.loc[name, "size"])),
        }
        for name in names
    ]

    # Which anonymised components separate the classes most? Measured on training data only.
    ty = train[config.TARGET] == 1
    ks = sorted(
        (
            {"feature": c, "ks": float(ks_2samp(train.loc[ty, c], train.loc[~ty, c]).statistic)}
            for c in data.PCA_COLUMNS
        ),
        key=lambda r: -r["ks"],
    )

    amt = df.groupby(config.TARGET)["Amount"]
    return {
        "timeline": timeline.to_dict(orient="records"),
        "hour_of_day": [
            {"hour": int(r.h), "transactions": int(r["size"]), "frauds": int(r["sum"]), "fraud_rate": float(r["mean"])}
            for _, r in hod.iterrows()
        ],
        "amount_bands": amount_bands,
        "amount_stats": {
            "legit_median": float(amt.median()[0]),
            "fraud_median": float(amt.median()[1]),
            "legit_mean": float(amt.mean()[0]),
            "fraud_mean": float(amt.mean()[1]),
            "fraud_max": float(amt.max()[1]),
        },
        "separation": ks[:12],
    }


def describe_split(name: str, part: pd.DataFrame) -> dict:
    return {
        "name": name,
        "rows": len(part),
        "frauds": int(part[config.TARGET].sum()),
        "fraud_rate": float(part[config.TARGET].mean()),
        "start_hour": float(part["Time"].min() / 3600),
        "end_hour": float(part["Time"].max() / 3600),
    }


def main(quick: bool = False) -> None:
    t0 = time.time()
    log("Loading and auditing data")
    raw = data.load_raw()
    audit = data.audit(raw)
    df = data.deduplicate(raw)
    split = data.time_split(df)
    log(f"{len(df):,} rows after removing {audit.duplicate_rows:,} duplicates")

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "assumptions": {"review_cost": config.REVIEW_COST, "tie_tolerance": TIE_TOLERANCE},
        "audit": asdict(audit),
        "clean_rows": len(df),
        "split": [describe_split(n, p) for n, p in (("Train", split.train), ("Validation", split.valid), ("Test", split.test))],
        "eda": eda(df, split.train),
    }

    X = {k: build_features(getattr(split, k)) for k in ("train", "valid", "test")}
    y = {k: getattr(split, k)[config.TARGET].to_numpy() for k in ("train", "valid", "test")}
    amount = {k: getattr(split, k)["Amount"].to_numpy() for k in ("train", "valid", "test")}

    # ------------------------------------------------------------------ model comparison
    pos_weight = float((y["train"] == 0).sum() / y["train"].sum())
    comparison, fitted, valid_scores = [], {}, {}
    for c in candidates(pos_weight):
        log(f"Fitting {c.name}")
        start = time.time()
        model = c.build().fit(X["train"], y["train"])
        secs = time.time() - start
        p = model.predict_proba(X["valid"])[:, 1]
        m = evaluation.ranking_metrics(y["valid"], p)
        comparison.append({"key": c.key, "name": c.name, "short": c.short, "complexity": c.complexity,
                           "params": c.params, "fit_seconds": round(secs, 1), **m})
        fitted[c.key], valid_scores[c.key] = model, p
        log(f"  validation PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  ({secs:.1f}s)")

    best_pr = max(r["pr_auc"] for r in comparison)
    contenders = [r for r in comparison if r["pr_auc"] >= best_pr - TIE_TOLERANCE]
    chosen = min(contenders, key=lambda r: (r["complexity"], -r["pr_auc"]))
    key = chosen["key"]
    model = fitted[key]
    log(f"Selected {chosen['name']}")

    # Keep only the best configuration of each model family for the chart.
    families: dict[str, dict] = {}
    for r in comparison:
        fam = "gbm" if r["key"].startswith("gbm") else r["key"]
        if fam not in families or r["pr_auc"] > families[fam]["pr_auc"]:
            families[fam] = r
    report["comparison"] = sorted(families.values(), key=lambda r: r["pr_auc"])
    report["search"] = comparison
    report["selected"] = {"key": key, "name": chosen["name"], "short": chosen["short"], "params": chosen["params"]}

    # ------------------------------------------------------------------ threshold (validation only)
    choice = evaluation.best_threshold(y["valid"], valid_scores[key], amount["valid"])
    threshold = choice["threshold"]
    report["threshold"] = {
        "value": threshold,
        "chosen_on": "validation",
        "validation": choice,
        "validation_default_0_5": evaluation.confusion_at(y["valid"], valid_scores[key], amount["valid"], 0.5),
    }
    log(f"Threshold {threshold:.4f} (validation net savings ${choice['net_savings']:,.0f})")

    # ------------------------------------------------------------------ test, scored once
    p_test = model.predict_proba(X["test"])[:, 1]
    yt, at = y["test"], amount["test"]
    at_t = evaluation.confusion_at(yt, p_test, at, threshold)
    at_t["net_savings"] = evaluation.net_savings(at_t)
    n_boot = 200 if quick else config.BOOTSTRAP_SAMPLES
    log(f"Bootstrapping test metrics ({n_boot} samples)")

    # Rule of thumb an analyst might use without a model: review the largest transactions.
    k = at_t["alerts"]
    largest = np.argsort(-at, kind="stable")[:k]
    rule_caught = int(yt[largest].sum())

    ranked = np.argsort(-p_test, kind="stable")
    capture = []
    for share in (0.001, 0.0025, 0.005, 0.01, 0.02):
        top = ranked[: max(1, int(round(share * len(yt))))]
        capture.append({"share": share, "reviewed": len(top), "frauds": int(yt[top].sum()),
                        "fraud_share": float(yt[top].sum() / yt.sum())})

    baseline_curves = {
        kk: {**evaluation.curves(yt, fitted[kk].predict_proba(X["test"])[:, 1])}
        for kk in ("logistic",)
    }
    report["test"] = {
        "rows": len(yt),
        "frauds": int(yt.sum()),
        "fraud_amount": float(at[yt == 1].sum()),
        "metrics": evaluation.ranking_metrics(yt, p_test),
        "ci95": evaluation.bootstrap_ci(yt, p_test, at, threshold, n=n_boot),
        "at_threshold": at_t,
        "at_default_0_5": evaluation.confusion_at(yt, p_test, at, 0.5),
        "amount_rule": {"alerts": k, "frauds_caught": rule_caught},
        "capture": capture,
        "sweep": evaluation.sweep(yt, p_test, at),
        # Every test transaction the dashboard's threshold slider can flag, plus every fraud,
        # so the dashboard recomputes counts exactly instead of interpolating.
        "points": [
            [int(i), round(float(p_test[i]), 6), int(yt[i]), round(float(at[i]), 2)]
            for i in np.flatnonzero((p_test >= POINT_FLOOR) | (yt == 1))
        ],
        "point_floor": POINT_FLOOR,
        "curves": {key: evaluation.curves(yt, p_test), **baseline_curves},
        "score_histogram": evaluation.score_histogram(yt, p_test),
        "top_alerts": [
            {
                "hour": float(split.test["Time"].iloc[i] / 3600),
                "amount": float(at[i]),
                "score": float(p_test[i]),
                "fraud": bool(yt[i]),
            }
            for i in ranked[:12]
        ],
    }

    # ------------------------------------------------------------------ explanations
    log("Explaining the model with SHAP")
    report["explain"] = explain.summarise(model, X["test"], yt, p_test, at, threshold, LABELS)

    # ------------------------------------------------------------------ outputs
    report["features"] = [{"key": f, "label": LABELS[f]} for f in FEATURES]
    report["runtime_seconds"] = round(time.time() - t0, 1)

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": threshold}, config.MODELS_DIR / "fraud_model.joblib")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(report, indent=1))
    config.DASHBOARD_REPORT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config.METRICS_PATH, config.DASHBOARD_REPORT)
    figures.write_all(report)
    log(f"Done in {report['runtime_seconds']}s. Report: {config.METRICS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap samples")
    main(**vars(ap.parse_args()))

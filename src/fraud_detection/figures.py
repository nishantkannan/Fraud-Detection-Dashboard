"""Static figures for the README, drawn from the same report the dashboard reads."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

INK, MODEL, REF, FRAUD = "#1d2a33", "#1f6f8b", "#9aa5ab", "#c2410c"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(REF)
    ax.spines["bottom"].set_color(REF)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.25)


def write_all(report: dict) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    key = report["selected"]["key"]
    test = report["test"]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for k, label, color, style in ((key, report["selected"]["name"], MODEL, "-"), ("logistic", "Logistic regression", REF, "--")):
        pts = test["curves"][k]["pr"]
        ax.plot([r for r, _ in pts], [p for _, p in pts], style, color=color, lw=2, label=label)
    ax.axhline(test["frauds"] / test["rows"], color=FRAUD, lw=1, ls=":", label="Random guessing")
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision (share of alerts that are fraud)",
           title="Precision-recall on the held-out test period", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "precision_recall.png")
    plt.close(fig)

    rows = report["explain"]["global"][:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.barh([r["label"] for r in rows], [r["mean_abs_shap"] for r in rows], color=MODEL)
    ax.set(xlabel="Mean |SHAP value| (log-odds)", title="What drives the fraud score")
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "shap_importance.png")
    plt.close(fig)

    sweep = test["sweep"]
    cost = report["assumptions"]["review_cost"]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot([s["threshold"] for s in sweep], [s["amount_caught"] - cost * s["alerts"] for s in sweep], color=MODEL, lw=2)
    ax.axvline(report["threshold"]["value"], color=FRAUD, ls="--", lw=1, label="Chosen on validation")
    ax.set(xscale="logit", xlabel="Alert threshold", ylabel="Net savings ($)",
           title=f"Net savings on the test period (review cost ${cost:.0f})")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "net_savings.png")
    plt.close(fig)

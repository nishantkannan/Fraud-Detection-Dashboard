"""Paths and settings shared by every step of the pipeline.

Everything that affects the published numbers lives here, so a reviewer can see the
assumptions in one place.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "creditcard.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
# The dashboard reads the same report, so the numbers on screen always match the run.
DASHBOARD_REPORT = ROOT / "dashboard" / "src" / "data" / "report.json"

SEED = 42
TARGET = "Class"

# Chronological split: the model is always scored on transactions that happen after the
# ones it learned from, the way it would be used in production.
TRAIN_SHARE = 0.60
VALID_SHARE = 0.20  # the remaining 0.20 is the test set, scored once at the end

# Business assumptions for choosing the alert threshold.
# A missed fraud costs the full transaction amount (chargeback). Every alert costs an
# analyst review. Both are deliberately simple and are exposed as sliders on the dashboard.
REVIEW_COST = 5.0  # dollars per alert reviewed

BOOTSTRAP_SAMPLES = 1000

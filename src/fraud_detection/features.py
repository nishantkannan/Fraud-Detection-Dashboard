"""Feature engineering. Every transform here is row-wise, so it cannot leak information
between the training, validation and test periods."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PCA_COLUMNS

FEATURES = [*PCA_COLUMNS, "log_amount", "hour_sin", "hour_cos"]

LABELS = {
    "log_amount": "Amount (log)",
    "hour_sin": "Time of day (sin)",
    "hour_cos": "Time of day (cos)",
    **{c: f"Component {c}" for c in PCA_COLUMNS},
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[PCA_COLUMNS].copy()
    out["log_amount"] = np.log1p(df["Amount"])
    # Time is seconds since the first transaction (recorded around midnight). Raw Time is
    # dropped: it only says how far into the two-day window a transaction is, which would
    # not generalise to a later period. Hour of day is encoded cyclically so 23:00 and
    # 01:00 are close together.
    hour = (df["Time"] % 86400) / 3600
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[FEATURES]

"""Load, validate and split the transactions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time", *PCA_COLUMNS, "Amount", config.TARGET]


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it in data/raw/."
        )
    df = pd.read_csv(path)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the file is not the dataset this pipeline was built for."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("Unexpected missing values")
    if not set(df[config.TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be 0/1")
    if (df["Amount"] < 0).any():
        raise ValueError("Negative transaction amounts")
    if not df["Time"].is_monotonic_increasing:
        raise ValueError("Rows are expected in time order")


@dataclass
class Audit:
    rows: int
    frauds: int
    fraud_rate: float
    duplicate_rows: int
    duplicate_frauds: int
    hours_covered: float
    fraud_amount_total: float


def audit(df: pd.DataFrame) -> Audit:
    dup = df.duplicated(keep="first")
    return Audit(
        rows=len(df),
        frauds=int(df[config.TARGET].sum()),
        fraud_rate=float(df[config.TARGET].mean()),
        duplicate_rows=int(dup.sum()),
        duplicate_frauds=int(df.loc[dup, config.TARGET].sum()),
        hours_covered=float(df["Time"].max() / 3600),
        fraud_amount_total=float(df.loc[df[config.TARGET] == 1, "Amount"].sum()),
    )


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicate rows would let the same transaction sit on both sides of a split."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_share=config.TRAIN_SHARE, valid_share=config.VALID_SHARE) -> Split:
    """Chronological split. Rows are cut by position after sorting on Time, so no
    transaction in a later set happens before one in an earlier set."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    a = int(np.floor(n * train_share))
    b = int(np.floor(n * (train_share + valid_share)))
    return Split(train=df.iloc[:a].copy(), valid=df.iloc[a:b].copy(), test=df.iloc[b:].copy())

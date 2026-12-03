"""Checks on the pieces that can silently go wrong: the split, the features and the cost model.
They use small synthetic frames, so they run in seconds without the raw data."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, data, evaluation
from fraud_detection.features import FEATURES, build_features


def synthetic(n=1000, frauds=20, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=data.PCA_COLUMNS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172800, n)))
    df["Amount"] = rng.exponential(80, n).round(2)
    df["Class"] = 0
    df.loc[rng.choice(n, frauds, replace=False), "Class"] = 1
    return df


def test_validate_accepts_expected_schema():
    data.validate(synthetic())


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns="V3"), "Missing columns"),
        (lambda d: d.assign(Amount=-d["Amount"]), "Negative"),
        (lambda d: d.assign(Class=2), "Target"),
        (lambda d: d.iloc[::-1], "time order"),
    ],
)
def test_validate_rejects_bad_input(mutate, message):
    with pytest.raises(ValueError, match=message):
        data.validate(mutate(synthetic()))


def test_split_is_chronological_and_complete():
    df = synthetic()
    s = data.time_split(df)
    assert len(s.train) + len(s.valid) + len(s.test) == len(df)
    assert s.train["Time"].max() <= s.valid["Time"].min()
    assert s.valid["Time"].max() <= s.test["Time"].min()
    assert len(s.train) == int(len(df) * config.TRAIN_SHARE)


def test_deduplicate_removes_exact_copies_only():
    df = synthetic(100)
    doubled = pd.concat([df, df.iloc[:5]]).sort_values("Time", kind="stable")
    assert len(data.deduplicate(doubled)) == len(df)
    assert data.audit(doubled).duplicate_rows == 5


def test_features_are_row_wise():
    """A row's features must not depend on which other rows are in the frame,
    otherwise information could leak between the train and test periods."""
    df = synthetic()
    full = build_features(df)
    part = build_features(df.iloc[100:200])
    pd.testing.assert_frame_equal(full.iloc[100:200], part)
    assert list(full.columns) == FEATURES
    assert "Time" not in full.columns and "Amount" not in full.columns


def test_hour_encoding_wraps_midnight():
    df = synthetic(3, frauds=1).assign(Time=[23.5 * 3600, 24.5 * 3600, 12 * 3600])
    f = build_features(df)
    late, early, noon = f[["hour_sin", "hour_cos"]].to_numpy()
    assert np.linalg.norm(late - early) < np.linalg.norm(late - noon)


def test_confusion_counts_and_dollars():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.6])
    amt = np.array([100.0, 50.0, 10.0, 5.0, 20.0])
    c = evaluation.confusion_at(y, p, amt, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1)
    assert c["amount_caught"] == 120 and c["amount_missed"] == 50
    assert evaluation.net_savings(c, review_cost=5) == 120 - 5 * 3


def test_best_threshold_trades_review_cost_against_dollars():
    y = np.array([1, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.6, 0.6])
    amt = np.array([10.0, 1, 1, 1])
    # Cheap reviews: still flag only the fraud, since flagging the rest only adds cost.
    assert evaluation.best_threshold(y, p, amt, review_cost=1)["alerts"] == 1
    # Reviews dearer than the fraud: flag nothing.
    assert evaluation.best_threshold(y, p, amt, review_cost=50)["alerts"] == 0

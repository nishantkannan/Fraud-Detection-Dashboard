"""Candidate models. Each is a scikit-learn compatible pipeline, so preprocessing is fitted
on the training period only."""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


@dataclass
class Candidate:
    key: str
    name: str
    short: str
    params: dict = field(default_factory=dict)
    complexity: int = 0  # used to break ties in favour of the simpler model

    def build(self):
        if self.key == "baseline":
            return DummyClassifier(strategy="prior")
        if self.key.startswith("logistic"):
            return Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=2000, random_state=config.SEED, **self.params)),
                ]
            )
        if self.key == "forest":
            return RandomForestClassifier(n_jobs=-1, random_state=config.SEED, **self.params)
        if self.key.startswith("gbm"):
            # Fixed number of rounds (no early stopping) so the run is deterministic and the
            # validation period stays untouched until models are compared.
            return HistGradientBoostingClassifier(early_stopping=False, random_state=config.SEED, **self.params)
        raise KeyError(self.key)


def candidates(pos_weight: float) -> list[Candidate]:
    """A small, deliberate search space. pos_weight is the legit:fraud ratio in training."""
    gbm_grid = [
        dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0),
        dict(max_iter=500, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0),
        dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
             class_weight={0: 1, 1: round(pos_weight ** 0.5, 1)}),
        dict(max_iter=200, learning_rate=0.1, max_depth=3, l2_regularization=0.5),
    ]
    return [
        Candidate("baseline", "Prior-only baseline", "Baseline", complexity=0),
        Candidate("logistic", "Logistic regression", "Logistic", {"C": 0.1}, complexity=1),
        Candidate("logistic_bal", "Logistic regression (class-weighted)", "Logistic (weighted)",
                  {"C": 0.1, "class_weight": "balanced"}, complexity=1),
        Candidate("forest", "Random forest", "Random forest",
                  {"n_estimators": 300, "min_samples_leaf": 2, "max_features": "sqrt"}, complexity=2),
        *[
            Candidate(f"gbm_{i}", f"Gradient boosting (config {i})", "Gradient boosting", p, complexity=3)
            for i, p in enumerate(gbm_grid, start=1)
        ],
    ]


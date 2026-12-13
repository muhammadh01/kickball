"""The estimator: guesses ball and turf values from what the robot measures during the tap."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .env import PROPERTIES
from .sim import PROBE_FEATURES


class Estimator:
    """A trained scikit-learn model plus the column order it expects."""

    def __init__(self, model):
        self.model = model

    def predict(self, features: dict[str, float]) -> dict[str, float]:
        x = np.array([[features[f] for f in PROBE_FEATURES]])
        y = self.model.predict(x)[0]
        return dict(zip(PROPERTIES, map(float, y)))

    def save(self, path: str | Path) -> None:
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str | Path) -> "Estimator":
        return cls(joblib.load(path))

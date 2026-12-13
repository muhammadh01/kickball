"""Train the estimator: from the light tap's measurements to mass, pressure and turf.

Run from the project folder:

    python -m scripts.train_estimator

Reads data/taps.csv. Writes models/estimator.joblib, results/estimator_metrics.json
and results/estimator_test.csv (true vs. estimated values on the test taps).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kickball.env import PROPERTIES
from kickball.estimator import Estimator
from kickball.sim import PROBE_FEATURES

NOISE = 0.02  # 2% random error on every sensor reading, like real sensors
MODELS, RESULTS = Path("models"), Path("results")


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    taps = pd.read_csv("data/taps.csv")
    rng = np.random.default_rng(0)
    x = taps[PROBE_FEATURES].to_numpy()
    x = x * (1 + NOISE * rng.standard_normal(x.shape))
    y = taps[PROPERTIES].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

    network = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=1000, early_stopping=True, random_state=0)
    model = make_pipeline(StandardScaler(),
                          TransformedTargetRegressor(regressor=network, transformer=StandardScaler()))
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    Estimator(model).save(MODELS / "estimator.joblib")

    metrics = {
        p: {"r2": round(float(r2_score(y_test[:, i], y_pred[:, i])), 3),
            "mae": float(f"{mean_absolute_error(y_test[:, i], y_pred[:, i]):.3g}")}
        for i, p in enumerate(PROPERTIES)
    }
    metrics["n_train"], metrics["n_test"], metrics["noise"] = len(x_train), len(x_test), NOISE
    (RESULTS / "estimator_metrics.json").write_text(json.dumps(metrics, indent=2))

    test = pd.DataFrame({**{f"true_{p}": y_test[:, i] for i, p in enumerate(PROPERTIES)},
                         **{f"est_{p}": y_pred[:, i] for i, p in enumerate(PROPERTIES)}})
    test.to_csv(RESULTS / "estimator_test.csv", index=False)
    for p in PROPERTIES:
        print(f"{p:<9} R^2 = {metrics[p]['r2']:.3f}   mean error = {metrics[p]['mae']}")


if __name__ == "__main__":
    main()

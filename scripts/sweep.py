"""Sensitivity sweep for RQ1: the same kick, one property changed at a time.

Run from the project folder:

    python -m scripts.sweep

Writes results/sweep.csv and results/speed_curves.csv.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from kickball import Ball, Turf, kick

HIP_SPEED = 4.0  # rad/s, the same kick every time
BASE_BALL = Ball(mass=0.43, pressure=1.0)
BASE_TURF = Turf(rolling=0.016, sliding=0.6)

# property -> values to try
SWEEPS = {
    "mass": [0.41, 0.42, 0.43, 0.44, 0.45],
    "pressure": [0.0, 0.25, 0.5, 0.75, 1.0],
    "rolling": [0.010, 0.016, 0.022, 0.028, 0.034, 0.040],
    "sliding": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}

# Distance vs. kick speed on three kinds of turf.
TURFS = {"short turf": 0.010, "medium grass": 0.025, "long grass": 0.040}
SPEEDS = np.linspace(1.5, 9.0, 16)

RESULTS = Path("results")


def setup_for(prop: str, value: float) -> tuple[Ball, Turf]:
    """The baseline ball and turf, with one property changed."""
    if prop in ("mass", "pressure"):
        return replace(BASE_BALL, **{prop: value}), BASE_TURF
    return BASE_BALL, replace(BASE_TURF, **{prop: value})


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for prop, values in SWEEPS.items():
        for value in values:
            r = kick(*setup_for(prop, value), hip_speed=HIP_SPEED)
            rows.append({"property": prop, "value": value,
                         "launch_speed_m_s": round(r.impact.launch_speed, 3),
                         "stop_distance_m": round(r.distance, 3)})
    write_csv(rows, RESULTS / "sweep.csv")

    curves = []
    for name, rolling in TURFS.items():
        for speed in SPEEDS:
            r = kick(BASE_BALL, replace(BASE_TURF, rolling=rolling), hip_speed=float(speed))
            curves.append({"turf": name, "rolling": rolling, "hip_speed": round(float(speed), 3),
                           "stop_distance_m": round(r.distance, 3)})
    write_csv(curves, RESULTS / "speed_curves.csv")

    base = kick(BASE_BALL, BASE_TURF, hip_speed=HIP_SPEED)
    print(f"Baseline kick: launch {base.impact.launch_speed:.2f} m/s, stops at {base.distance:.2f} m")
    for prop in SWEEPS:
        d = [r["stop_distance_m"] for r in rows if r["property"] == prop]
        print(f"  {prop:<9} stop point moves {max(d) - min(d):.2f} m")


if __name__ == "__main__":
    main()

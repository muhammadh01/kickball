"""Data acquisition: light taps for the estimator, and random kicks.

Run from the project folder:

    python -m scripts.collect_data --taps 20000 --kicks 5000

Writes data/taps.csv (what the robot measures during the tap, with the true ball and
turf values) and data/kicks.csv (random kicks and where the ball stopped).
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from kickball.env import make_ball_turf, sample_conditions
from kickball.sim import KICK_SPEED_RANGE, kick, probe

DATA = Path("data")
KICK_SEED_OFFSET = 1_000_000  # taps and kicks never share a random seed


def one_tap(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    values = sample_conditions(rng)
    return {"seed": seed, **values, **probe(*make_ball_turf(values))}


def one_kick(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    values = sample_conditions(rng)
    speed = float(rng.uniform(*KICK_SPEED_RANGE))
    result = kick(*make_ball_turf(values), hip_speed=speed)
    impact = result.impact
    return {"seed": seed, **values, "hip_speed": speed, "foot_speed": impact.foot_speed,
            "launch_speed": impact.launch_speed, "contact_time": impact.contact_time,
            "peak_force": impact.peak_force, "distance": result.distance, "time": result.time}


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taps", type=int, default=20000)
    parser.add_argument("--kicks", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)

    with Pool(args.workers) as pool:
        start = time.time()
        taps = pool.map(one_tap, range(args.taps), chunksize=250)
        write_csv(taps, DATA / "taps.csv")
        print(f"{len(taps)} taps in {time.time() - start:.0f} s -> {DATA / 'taps.csv'}")

        start = time.time()
        kicks = pool.map(one_kick, range(KICK_SEED_OFFSET, KICK_SEED_OFFSET + args.kicks), chunksize=100)
        write_csv(kicks, DATA / "kicks.csv")
        print(f"{len(kicks)} kicks in {time.time() - start:.0f} s -> {DATA / 'kicks.csv'}")


if __name__ == "__main__":
    main()

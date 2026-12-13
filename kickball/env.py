"""Gymnasium environment: one episode is one kick at a target.

Three versions of the robot see different things before they kick:
  * blind      -> only the target distance
  * oracle     -> the target plus the true ball and turf values (best case)
  * estimator  -> the target plus the values estimated from the light tap

The action is one number in [-1, 1], mapped to the hip swing speed.
The reward is minus the distance (in metres) between where the ball stops and the target.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scene import PRESSURE_RANGE, ROLLING_RANGE, SIZE5_MASS, SLIDING_RANGE, Ball, Turf
from .sim import KICK_SPEED_RANGE, kick, probe

TARGET_RANGE = (3.0, 12.0)  # m
PROPERTY_RANGES = {
    "mass": SIZE5_MASS,
    "pressure": PRESSURE_RANGE,
    "rolling": ROLLING_RANGE,
    "sliding": SLIDING_RANGE,
}
PROPERTIES = list(PROPERTY_RANGES)
MODES = ("blind", "oracle", "estimator")


def to_unit(value: float, low: float, high: float) -> float:
    """Scale a value from [low, high] to [-1, 1]; neural networks learn best with small inputs."""
    return 2.0 * (value - low) / (high - low) - 1.0


def action_to_speed(action: float) -> float:
    low, high = KICK_SPEED_RANGE
    a = float(np.clip(action, -1.0, 1.0))
    return low + (a + 1.0) / 2.0 * (high - low)


def sample_conditions(rng: np.random.Generator, overrides: dict | None = None) -> dict[str, float]:
    """Random ball and turf values, each uniform in its training range."""
    values = {name: float(rng.uniform(*rng_range)) for name, rng_range in PROPERTY_RANGES.items()}
    values.update(overrides or {})
    return values


def make_ball_turf(values: dict[str, float]) -> tuple[Ball, Turf]:
    return (Ball(mass=values["mass"], pressure=values["pressure"]),
            Turf(rolling=values["rolling"], sliding=values["sliding"]))


class KickEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, mode: str = "blind", estimator=None, overrides: dict | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "estimator" and estimator is None:
            raise ValueError("estimator mode needs a trained estimator")
        self.mode, self.estimator, self.overrides = mode, estimator, overrides
        n_obs = 1 if mode == "blind" else 1 + len(PROPERTIES)
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.values: dict[str, float] = {}
        self.target = 0.0
        self.seen: dict[str, float] = {}

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.values = sample_conditions(self.np_random, self.overrides)
        self.target = float(self.np_random.uniform(*TARGET_RANGE))
        if self.mode == "oracle":
            self.seen = dict(self.values)
        elif self.mode == "estimator":
            self.seen = self.estimator.predict(probe(*make_ball_turf(self.values)))
        else:
            self.seen = {}
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        obs = [to_unit(self.target, *TARGET_RANGE)]
        if self.mode != "blind":
            obs += [to_unit(self.seen[p], *PROPERTY_RANGES[p]) for p in PROPERTIES]
        return np.clip(np.array(obs, dtype=np.float32), -3.0, 3.0)

    def step(self, action):
        speed = action_to_speed(float(np.asarray(action).reshape(-1)[0]))
        result = kick(*make_ball_turf(self.values), hip_speed=speed)
        error = abs(result.distance - self.target)
        info = {"target": self.target, "distance": result.distance, "error": error,
                "hip_speed": speed, **self.values}
        return self._obs(), -error, True, False, info

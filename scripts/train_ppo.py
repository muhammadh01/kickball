"""Train a PPO policy for one version of the robot: blind, oracle or estimator.

Run from the project folder:

    python -m scripts.train_ppo --mode blind --steps 50000

Writes models/ppo_<mode>.zip, results/ppo_<mode>_train.csv (every training kick) and
results/ppo_<mode>_eval.csv (the same 500 test kicks for every mode, plus 200 kicks
with a wet ball of 0.50 kg, heavier than anything seen in training).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import pandas as pd
import torch
from stable_baselines3 import PPO

from kickball.env import KickEnv
from kickball.estimator import Estimator

MODELS, RESULTS = Path("models"), Path("results")
TEST_SEED = 50_000  # test kicks use seeds the training never sees
UNSEEN = {"mass": 0.50}  # a wet ball


class Recorder(gym.Wrapper):
    """Keeps a row for every kick, so we can draw the learning curve."""

    def __init__(self, env):
        super().__init__(env)
        self.rows = []

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.rows.append({k: info[k] for k in ("target", "distance", "error", "hip_speed")})
        return obs, reward, terminated, truncated, info


def evaluate(model, mode: str, estimator, n: int, overrides=None, label: str = "test") -> list[dict]:
    env = KickEnv(mode, estimator, overrides)
    rows = []
    for i in range(n):
        obs, _ = env.reset(seed=TEST_SEED + i)  # same ball, turf and target for every mode
        action, _ = model.predict(obs, deterministic=True)
        *_, info = env.step(action)
        rows.append({"set": label, **info})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["blind", "oracle", "estimator"], required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-std", type=float, default=-1.0, help="start value of log(action noise)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    estimator = Estimator.load(MODELS / "estimator.joblib") if args.mode == "estimator" else None
    env = Recorder(KickEnv(args.mode, estimator))
    # One kick per episode, so there is nothing to discount: gamma does not matter here.
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=10, learning_rate=args.lr,
                policy_kwargs={"net_arch": [64, 64], "log_std_init": args.log_std},
                seed=args.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps)
    model.save(MODELS / f"ppo_{args.mode}")
    pd.DataFrame(env.rows).to_csv(RESULTS / f"ppo_{args.mode}_train.csv", index_label="kick")

    rows = evaluate(model, args.mode, estimator, 500) + \
        evaluate(model, args.mode, estimator, 200, UNSEEN, "wet ball")
    evaluation = pd.DataFrame(rows)
    evaluation.to_csv(RESULTS / f"ppo_{args.mode}_eval.csv", index=False)
    for label, group in evaluation.groupby("set", sort=False):
        print(f"{args.mode} ({label}): mean error {group.error.mean():.2f} m, "
              f"median {group.error.median():.2f} m, hits within 0.5 m {(group.error <= 0.5).mean():.0%}")


if __name__ == "__main__":
    main()

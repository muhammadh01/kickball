# kickball

A robot leg learns to kick a football so it stops right on a target, on any grass.

> **Work in progress.** Next: PPO uses the knee too, aiming left and right, and tests on unseen turf and noisier sensors.

![A simulated robot leg kicks a football to a red target](media/kick.gif)

The same kick rolls 10 m on short turf but only 4 m on long grass. So the robot first
**taps the ball lightly**, **estimates** the ball and the turf from that tap, and then **kicks**.

![Long grass: the blind robot stops 2.08 m short, the robot that taps first stops 0.05 m from the target](media/blind_vs_estimate.gif)

## First results

| | Blind | With estimate | Knows true values |
| --- | --- | --- | --- |
| Average miss | 2.03 m | **0.17 m** | 0.16 m |
| Within 0.5 m of the target | 15% | **95%** | 97% |

<p>
  <img src="results/figures/ppo_learning.png" width="49%" alt="Training: the blind robot stays near 2 m error, the others drop below 0.2 m">
  <img src="results/figures/ppo_results.png" width="49%" alt="Average miss on 500 test kicks per policy">
</p>

![One light tap reveals turf rolling resistance, ball pressure and sliding friction](results/figures/estimator.png)

## How it works

1. **Tap:** the leg touches the ball lightly and measures foot speed, ball speed, contact time and force.
2. **Estimate:** a small neural network turns that into turf rolling resistance, ball pressure and turf friction.
3. **Kick:** a PPO policy picks the swing speed so the ball stops on the target.

All data comes from the MuJoCo simulation: 20,000 taps and 5,000 kicks.

## What is here

| File | What it does |
| --- | --- |
| `kickball/scene.py` | The MuJoCo scene: size-5 football, pitch, and a robot leg with hip, knee and ankle. |
| `kickball/sim.py` | The light tap (`probe`), the kick (`kick`), and physics checks (`drop_test`, `roll_test`). |
| `kickball/env.py` | Gymnasium environment, one kick per episode: `blind`, `estimator` or `oracle`. |
| `kickball/estimator.py` | Loads and runs the trained estimator. |
| `scripts/collect_data.py` | Generates the taps and kicks in `data/`. |
| `scripts/sweep.py` | Same kick, one property changed at a time. |
| `scripts/train_estimator.py` | Trains the estimator on the taps. |
| `scripts/train_ppo.py` | Trains and tests a PPO policy. |
| `scripts/make_figures.py` | Draws the charts in `results/figures/`. |
| `scripts/render_kick.py`, `scripts/render_gif.py` | Pictures and GIFs of the kick (need OpenGL; GIFs need ffmpeg). |
| `tests/test_physics.py` | Checks the physics against the FIFA drop test and simple formulas. |

## Run it

```bash
pip install -r requirements.txt
pytest
python -m scripts.collect_data
python -m scripts.train_estimator
python -m scripts.train_ppo --mode estimator   # also: blind, oracle
python -m scripts.make_figures
```

---

Made for *Practical Work in AI*. Built with MuJoCo, Gymnasium, Stable-Baselines3, PyTorch and scikit-learn.

# kickball

Simulated robot kick for *Practical Work in AI* (340.912, JKU), Task 21:
**Kicking a Ball: learning ball and turf properties for an accurate kick.**

A robot leg taps a football lightly, estimates the ball and the turf from that tap,
and then kicks so the ball stops at a target 3–12 m away. Everything runs in MuJoCo.

## What is here

| File | What it does |
| --- | --- |
| `kickball/scene.py` | The MuJoCo scene: size-5 football, pitch, and a robot leg with hip, knee and ankle. Ball mass, ball pressure and turf are parameters. |
| `kickball/sim.py` | The light tap (`probe`), the kick (`kick`), and physics checks (`drop_test`, `roll_test`). |
| `kickball/env.py` | Gymnasium environment, one kick per episode, in three versions: `blind`, `estimator`, `oracle`. |
| `kickball/estimator.py` | Loads and runs the trained estimator. |
| `scripts/collect_data.py` | Data acquisition: 20,000 light taps and 5,000 random kicks → `data/`. |
| `scripts/sweep.py` | RQ1 sensitivity sweep: the same kick, one property changed at a time. |
| `scripts/train_estimator.py` | Trains the estimator (scikit-learn MLP) on the taps, with 2% sensor noise. |
| `scripts/train_ppo.py` | Trains a PPO policy (Stable-Baselines3) and tests it on the same 500 + 200 kicks. |
| `scripts/make_figures.py` | Draws the charts in `results/figures/`. |
| `scripts/render_kick.py` | Renders pictures of a kick (needs OpenGL, e.g. `MUJOCO_GL=egl`). |
| `tests/test_physics.py` | 13 checks against real numbers (FIFA drop test) and simple formulas. |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # physics checks, about a second
python -m scripts.collect_data           # ~2 min on 2 cores
python -m scripts.sweep
python -m scripts.train_estimator
python -m scripts.train_ppo --mode blind     # ~10 min each
python -m scripts.train_ppo --mode oracle
python -m scripts.train_ppo --mode estimator
python -m scripts.make_figures
```

`data/`, `models/` and `results/` already hold the outputs of these commands.

## How the physics is modelled

- **Ball:** hollow sphere, radius 0.11 m, mass 0.41–0.45 kg (size 5).
- **Pressure:** sets the contact time (8–14 ms) and the bounce, through MuJoCo's contact stiffness and
  damping (`solref`). At full pressure the ball rebounds 1.44 m from a 2 m drop, inside the
  FIFA Quality Pro range of 1.35–1.55 m.
- **Turf:** sliding friction 0.4–0.9 and rolling resistance 0.010–0.040 m (`condim="6"`).
- **Leg:** thigh and shank 0.42 m each. A torque-limited velocity servo drives the hip; knee and
  ankle hold the leg straight. The policy chooses the hip swing speed (1.5–9 rad/s).
- **Light tap:** a slow swing (0.8 rad/s) that measures foot speed, ball launch speed, contact time,
  peak contact force, and ball speed 0.25 s and 0.5 s later.

## Results so far (M3)

PPO policies after 40,000 training kicks each, tested on the same kicks:

| | Blind | With estimate | Knows true values |
| --- | --- | --- | --- |
| Mean distance from target, 500 test kicks | 2.03 m | 0.17 m | 0.16 m |
| Kicks within 0.5 m of the target | 15% | 95% | 97% |
| Wet ball (0.50 kg, never seen), 200 kicks | 2.09 m | 0.23 m | 0.24 m |

Estimator from one light tap (R², 4,000 test taps, 2% sensor noise): turf rolling resistance 0.98,
ball pressure 0.97, turf sliding friction 0.92, ball mass 0.06.

Sensitivity (same kick at 4 rad/s, one property changed at a time): turf rolling resistance moves
the stop point 6.5 m, ball pressure 1.1 m, sliding friction 1.0 m, ball mass 0.2 m.

## Known limits

- The policy sets one number per kick (swing speed); it does not control each joint.
- No air drag. The soft-ball values and contact times are assumptions.
- In MuJoCo, sliding and rolling friction share one friction cone, so with low sliding friction the
  rolling resistance is 3–8% weaker than the textbook formula.

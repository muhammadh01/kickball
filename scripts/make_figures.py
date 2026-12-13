"""Charts for the progress report, drawn from the CSV files in data/ and results/.

Run from the project folder (after the other scripts):

    python -m scripts.make_figures

Writes PNG charts to results/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS, FIGURES = Path("results"), Path("results/figures")

# JKU template colours; text stays in grey ink, never in a series colour.
BLUE, BERRY, GREY = "#046E98", "#9C477B", "#808288"
BLUES = ["#86BDD8", "#3A8FB7", "#034E6C"]  # light -> dark for short -> long grass
INK, INK_SOFT, GRID = "#1A1A1A", "#55565B", "#E4E4E4"
MODE_COLOURS = {"blind": GREY, "estimator": BLUE, "oracle": BERRY}
MODE_NAMES = {"blind": "Blind", "estimator": "With estimate", "oracle": "Knows true values"}
NAMES = {"mass": "Ball mass", "pressure": "Ball pressure", "rolling": "Turf rolling resistance",
         "sliding": "Turf sliding friction"}
RANGES = {"mass": "0.41–0.45 kg", "pressure": "soft to full", "rolling": "0.010–0.040 m",
          "sliding": "0.4–0.9"}

plt.rcParams.update({
    "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 13,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SOFT, "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def tidy(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def sensitivity() -> None:
    sweep = pd.read_csv(RESULTS / "sweep.csv")
    spans = (sweep.groupby("property")["stop_distance_m"].agg(lambda d: d.max() - d.min())
             .sort_values())
    fig, ax = plt.subplots(figsize=(8.83, 4.83))
    labels = [f"{NAMES[p]}\n{RANGES[p]}" for p in spans.index]
    bars = ax.barh(labels, spans.values, height=0.55, color=BLUE)
    for bar, v in zip(bars, spans.values):
        ax.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"{v:.1f} m", va="center", color=INK)
    ax.set_xlim(0, spans.max() * 1.15)
    ax.set_xlabel("How far the stop point moves across the range (m)")
    tidy(ax, "x")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "sensitivity.png")
    plt.close(fig)


def speed_curves() -> None:
    curves = pd.read_csv(RESULTS / "speed_curves.csv")
    fig, ax = plt.subplots(figsize=(7.89, 4.83))
    ax.axhspan(3, 12, color="#F1F1F1", zorder=0)
    ax.text(1.6, 10.9, "target range 3–12 m", color=INK_SOFT, fontsize=12)
    for colour, (name, group) in zip(BLUES, curves.groupby("rolling", sort=True)):
        label = group.turf.iloc[0]
        ax.plot(group.hip_speed, group.stop_distance_m, color=colour, linewidth=2.2)
        x, y = group.hip_speed.iloc[-1], group.stop_distance_m.iloc[-1]
        if y > 30:  # line leaves the chart: label it on its left side instead
            inside = group[group.stop_distance_m <= 22].iloc[-1]
            ax.text(inside.hip_speed - 0.2, inside.stop_distance_m, label, color=INK,
                    va="center", ha="right", fontsize=12)
        else:
            ax.text(x + 0.12, y, label, color=INK, va="center", fontsize=12)
    ax.set_ylim(0, 32)
    ax.set_xlim(1.4, 10.6)
    ax.set_xlabel("Hip swing speed of the kick (rad/s)")
    ax.set_ylabel("Where the ball stops (m)")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "speed_curves.png")
    plt.close(fig)


def estimator() -> None:
    test = pd.read_csv(RESULTS / "estimator_test.csv").sample(1500, random_state=0)
    metrics = json.loads((RESULTS / "estimator_metrics.json").read_text())
    order = ["rolling", "pressure", "sliding", "mass"]
    fig, axes = plt.subplots(1, 4, figsize=(12.07, 3.7))
    for ax, p in zip(axes, order):
        t, e = test[f"true_{p}"], test[f"est_{p}"]
        lo, hi = t.min(), t.max()
        ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=1)
        ax.scatter(t, e, s=5, alpha=0.35, color=BLUE, linewidths=0)
        ax.set_title(f"{NAMES[p]}\nR² = {metrics[p]['r2']:.2f}", fontsize=13)
        ax.set_xlabel("true")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        tidy(ax, "both")
        ax.locator_params(nbins=4)
    axes[0].set_ylabel("estimated from one tap")
    fig.tight_layout()
    fig.savefig(FIGURES / "estimator.png")
    plt.close(fig)


def ppo_learning() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ends = []
    for mode in ("blind", "estimator", "oracle"):
        path = RESULTS / f"ppo_{mode}_train.csv"
        if not path.exists():
            continue
        train = pd.read_csv(path)
        smooth = train.error.rolling(1000, min_periods=200).mean()
        ax.plot(train.kick, smooth, color=MODE_COLOURS[mode], linewidth=2.2)
        ends.append([smooth.iloc[-1], train.kick.iloc[-1], mode])
    if not ends:
        plt.close(fig)
        return
    # Line-end labels, pushed apart so lines that end close together stay readable.
    ends.sort()
    gap = 0.35
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, x, mode in ends:
        ax.text(x * 1.01, y, MODE_NAMES[mode], color=INK, va="center", fontsize=12)
    ax.set_xlabel("Training kicks")
    ax.set_ylabel("Distance from target (m),\nmean of last 1,000 kicks")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "ppo_learning.png")
    plt.close(fig)


def ppo_results() -> None:
    rows = []
    for mode in ("blind", "estimator", "oracle"):
        path = RESULTS / f"ppo_{mode}_eval.csv"
        if path.exists():
            ev = pd.read_csv(path)
            for label, group in ev.groupby("set", sort=False):
                rows.append({"mode": mode, "set": label, "mean_error": group.error.mean(),
                             "median_error": group.error.median(),
                             "hit_rate": (group.error <= 0.5).mean(), "n": len(group)})
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "ppo_summary.csv", index=False)
    test = table[table.set == "test"].set_index("mode")
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    modes = [m for m in ("blind", "estimator", "oracle") if m in test.index]
    bars = ax.bar([MODE_NAMES[m] for m in modes], [test.loc[m, "mean_error"] for m in modes],
                  width=0.55, color=[MODE_COLOURS[m] for m in modes])
    for bar, m in zip(bars, modes):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{test.loc[m, 'mean_error']:.2f} m", ha="center", color=INK)
    ax.set_ylabel("Mean distance from target (m)")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "ppo_results.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sensitivity()
    speed_curves()
    estimator()
    ppo_learning()
    ppo_results()
    print("charts in", FIGURES)


if __name__ == "__main__":
    main()

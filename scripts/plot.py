"""Make the README figures from runs/<group>_s<seed>/progress.csv and results/robustness.json.

  python scripts/plot.py --groups nominal dr
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"nominal": "#8a94a6", "dr": "#2f5bd3"}
LABELS = {"nominal": "Nominal (no randomization)", "dr": "Domain randomization"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eef1f6", lw=0.8)


def learning_curves(groups):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    grid_x = np.linspace(0, 1.5e6, 150)
    for g in groups:
        curves = []
        for d in sorted(Path("runs").glob(f"{g}_s*")):
            data = np.genfromtxt(d / "progress.csv", delimiter=",", names=True)
            ok = ~np.isnan(data["mean_return"])
            curves.append(np.interp(grid_x, data["step"][ok], data["mean_return"][ok]))
        c = np.array(curves)
        m, s = c.mean(0), c.std(0)
        ax.plot(grid_x / 1e6, m, color=COLORS[g], lw=2, label=f"{LABELS[g]} ({len(c)} seeds)")
        ax.fill_between(grid_x / 1e6, m - s, m + s, color=COLORS[g], alpha=0.18, lw=0)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("episode return during training")
    ax.set_title("PPO on Hopper-v5: mean ± std across seeds")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig("results/learning_curves.png", dpi=150)


def robustness(res, groups):
    F, M = res["friction"], res["mass"]
    mean_grids = {g: np.mean([r["grid"] for r in res["groups"][g].values()], axis=0) for g in groups}
    vmax = max(g.max() for g in mean_grids.values())

    fig, axes = plt.subplots(1, len(groups), figsize=(5.3 * len(groups), 3.9), squeeze=False)
    for ax, g in zip(axes[0], groups):
        grid = mean_grids[g]
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax, origin="lower", aspect="auto")
        for i in range(len(M)):
            for j in range(len(F)):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if grid[i, j] > 0.6 * vmax else "#1b2230")
        nom = (M.index(1.0), F.index(1.0))
        ax.add_patch(plt.Rectangle((nom[1] - 0.5, nom[0] - 0.5), 1, 1, fill=False, ec="#d9480f", lw=1.6))
        ax.set_xticks(range(len(F)), [f"{f:g}x" for f in F])
        ax.set_yticks(range(len(M)), [f"{m:g}x" for m in M])
        ax.set_xlabel("ground friction scale")
        ax.set_ylabel("body mass scale")
        ax.set_title(f"{LABELS[g]}: mean {grid.mean():.0f}")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label="episode return (mean over seeds)")
    fig.suptitle("Return under unseen friction and mass (orange box = training dynamics)", y=1.02, fontsize=11)
    fig.savefig("results/robustness_heatmap.png", dpi=150, bbox_inches="tight")

    titles = {"motor_strength": "Motor strength scale", "action_delay": "Action latency (control steps)",
              "obs_noise_std": "Sensor noise (std)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, key in zip(axes, res["sweeps"]):
        x = res["sweeps"][key]
        for g in groups:
            ys = np.array([r["sweeps"][key] for r in res["groups"][g].values()])
            m, s = ys.mean(0), ys.std(0)
            ax.errorbar(x, m, yerr=s, marker="o", lw=2, capsize=3, color=COLORS[g], label=LABELS[g])
        ax.set_title(titles[key])
        ax.set_ylabel("episode return")
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Single-factor stress tests (mean ± std across seeds)", y=1.03, fontsize=11)
    fig.tight_layout()
    fig.savefig("results/robustness_sweeps.png", dpi=150, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["nominal", "dr"])
    args = p.parse_args()
    Path("results").mkdir(exist_ok=True)
    learning_curves(args.groups)
    rp = Path("results/robustness.json")
    if rp.exists():
        robustness(json.loads(rp.read_text()), args.groups)
    print("saved figures to results/")


if __name__ == "__main__":
    main()

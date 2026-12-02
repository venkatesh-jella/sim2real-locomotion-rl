"""Retarget a human leg motion onto a robot leg with different proportions.

  python scripts/retarget_demo.py
Writes results/retarget.png and prints the IK tracking error.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2r.kinematics import PlanarChain, retarget, synthetic_gait  # noqa: E402

# Human leg: thigh 0.45 m, shin 0.43 m, foot 0.10 m.
human = PlanarChain([0.45, 0.43, 0.10])
# Robot leg: shorter thigh, longer shin, tighter joint limits (knee only bends backward).
robot = PlanarChain([0.38, 0.42, 0.08], joint_limits=[(-1.0, 1.0), (-1.6, 0.0), (-0.6, 0.6)])


def main() -> None:
    human_q = synthetic_gait()
    robot_q, err = retarget(human_q, human, robot)
    print(f"frames {len(err)} | mean IK error {1000 * err.mean():.2f} mm | max {1000 * err.max():.2f} mm")
    print(f"robot joint ranges (rad): " + ", ".join(f"[{a:.2f}, {b:.2f}]" for a, b in
                                                    zip(robot_q.min(0), robot_q.max(0))))

    scale = robot.lengths.sum() / human.lengths.sum()
    human_foot = np.array([scale * human.end_effector(q) for q in human_q])
    robot_foot = np.array([robot.end_effector(q) for q in robot_q])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for k in range(0, len(robot_q), 12):
        hp, rp = human.forward(human_q[k]) * scale, robot.forward(robot_q[k])
        ax.plot(hp[:, 0], hp[:, 1], color="#9aa4b5", lw=1.5, alpha=0.8)
        ax.plot(rp[:, 0], rp[:, 1], color="#2f5bd3", lw=2, marker="o", ms=3)
    ax.plot(human_foot[:, 0], human_foot[:, 1], "--", color="#9aa4b5", lw=1, label="human foot path (scaled)")
    ax.plot(robot_foot[:, 0], robot_foot[:, 1], color="#2f5bd3", lw=1, label="robot foot path (IK)")
    ax.set_aspect("equal")
    ax.set_title("Leg poses: human (grey, scaled) vs. robot (blue)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_ylim(-1.0, 0.08)
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    ax = axes[1]
    names = ["hip", "knee", "ankle"]
    colors = ["#2f5bd3", "#1f7a4d", "#8a5a00"]
    for j in range(3):
        ax.plot(human_q[:, j], "--", color=colors[j], alpha=0.5, lw=1)
        ax.plot(robot_q[:, j], color=colors[j], lw=2, label=f"{names[j]} (robot)")
    ax.axhline(0, color="#dfe3ea", lw=1)
    ax.set_title("Joint angles over one gait cycle (dashed = human)")
    ax.set_xlabel("frame"); ax.set_ylabel("angle (rad)")
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/retarget.png", dpi=150)
    print("saved results/retarget.png")


if __name__ == "__main__":
    main()

"""Forward / inverse kinematics and motion retargeting for a planar leg chain.

Humanoid RL pipelines often learn from human motion capture. The human and the robot
have different limb lengths and joint limits, so each motion frame is *retargeted*:
we take the human's key points (here, the foot position relative to the hip), scale
them to the robot's size, and solve inverse kinematics for robot joint angles that
reach them while respecting joint limits.

Convention: angles are measured from straight down (the -y axis), counter-clockwise
positive, and each joint angle is relative to the previous link.
"""

from __future__ import annotations

import numpy as np


class PlanarChain:
    def __init__(self, link_lengths, joint_limits=None):
        self.lengths = np.asarray(link_lengths, dtype=float)
        n = len(self.lengths)
        self.limits = np.asarray(joint_limits if joint_limits is not None else [(-np.pi, np.pi)] * n, dtype=float)

    @property
    def n(self) -> int:
        return len(self.lengths)

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Joint angles -> positions of every joint and the end effector, shape [n+1, 2]."""
        pts = [np.zeros(2)]
        theta = 0.0
        for qi, li in zip(q, self.lengths):
            theta += qi
            pts.append(pts[-1] + li * np.array([np.sin(theta), -np.cos(theta)]))
        return np.array(pts)

    def end_effector(self, q: np.ndarray) -> np.ndarray:
        return self.forward(q)[-1]

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytic 2 x n Jacobian of the end-effector position."""
        pts = self.forward(q)
        ee = pts[-1]
        J = np.zeros((2, self.n))
        for i in range(self.n):
            r = ee - pts[i]                 # lever arm from joint i to the end effector
            J[:, i] = [-r[1], r[0]]         # z-axis cross r
        return J

    def orientation(self, q: np.ndarray) -> float:
        """Absolute angle of the last link (e.g. the foot's pitch)."""
        return float(np.sum(q))

    def inverse(self, target: np.ndarray, q0: np.ndarray | None = None, target_angle: float | None = None,
                angle_weight: float = 0.3, damping: float = 0.05, tol: float = 1e-5,
                max_iters: int = 300) -> tuple[np.ndarray, float]:
        """Damped least-squares IK. Robust near singularities (e.g. a straight knee).

        If `target_angle` is given, the last link's absolute angle is also tracked
        (weighted by `angle_weight` metres per radian), which removes the redundancy
        of a 3-joint leg and keeps the foot flat like the human's.
        Returns (q, final end-effector position error in metres).
        """
        q = np.array(q0 if q0 is not None else np.full(self.n, 0.1), dtype=float)
        for _ in range(max_iters):
            err = target - self.end_effector(q)
            J = self.jacobian(q)
            if target_angle is not None:
                err = np.append(err, angle_weight * (target_angle - self.orientation(q)))
                J = np.vstack([J, angle_weight * np.ones(self.n)])
            if np.linalg.norm(err) < tol:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(err)), err)
            q = np.clip(q + dq, self.limits[:, 0], self.limits[:, 1])
        return q, float(np.linalg.norm(target - self.end_effector(q)))


def retarget(human_q: np.ndarray, human: PlanarChain, robot: PlanarChain,
             match_orientation: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Retarget a joint-angle trajectory [T, n_h] from a human leg to a robot leg.

    Per frame: scale the human foot position by the ratio of leg lengths, keep the
    human foot pitch, and solve IK on the robot, warm-started from the previous frame
    so the result is smooth in time. Returns (robot_q [T, n_r], position error [T]).
    """
    scale = robot.lengths.sum() / human.lengths.sum()
    out, errs = [], []
    q_prev = np.zeros(robot.n) + np.array([0.0, -0.1] + [0.0] * (robot.n - 2))
    for qh in human_q:
        target = scale * human.end_effector(qh)
        angle = human.orientation(qh) if match_orientation else None
        q, e = robot.inverse(target, q0=q_prev, target_angle=angle)
        out.append(q)
        errs.append(e)
        q_prev = q
    return np.array(out), np.array(errs)


def synthetic_gait(T: int = 120, hip_amp: float = 0.45, knee_amp: float = 0.6) -> np.ndarray:
    """A simple periodic hip/knee/ankle walking pattern, standing in for motion-capture data."""
    t = np.linspace(0, 2 * np.pi, T)
    hip = hip_amp * np.sin(t)
    knee = -knee_amp * np.clip(np.sin(t + np.pi / 3), 0, None) - 0.05
    ankle = 0.2 * np.sin(t - np.pi / 4)
    return np.stack([hip, knee, ankle], axis=1)

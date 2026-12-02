"""MuJoCo environments with domain randomization for sim-to-real robustness.

The real robot never matches the simulator exactly: friction, link masses, motor
strength, sensor noise and control latency all differ. Domain randomization trains
the policy across a distribution of these parameters, so that the real robot looks
like just another sample from training.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np


@dataclass
class DRConfig:
    """Ranges are multiplicative scales around the nominal model values."""

    friction: tuple[float, float] = (0.5, 1.5)
    mass: tuple[float, float] = (0.7, 1.3)
    motor_strength: tuple[float, float] = (0.8, 1.2)
    obs_noise_std: float = 0.01          # added to every observation, in raw units
    max_action_delay: int = 1            # control steps of latency, sampled per episode
    push_prob: float = 0.0               # chance per step of a random torso shove
    push_magnitude: float = 0.0

    @staticmethod
    def none() -> "DRConfig":
        return DRConfig(friction=(1, 1), mass=(1, 1), motor_strength=(1, 1),
                        obs_noise_std=0.0, max_action_delay=0)


@dataclass
class Perturbation:
    """A fixed, deterministic change to the dynamics, used for robustness evaluation."""

    friction: float = 1.0
    mass: float = 1.0
    motor_strength: float = 1.0
    action_delay: int = 0
    obs_noise_std: float = 0.0


class DynamicsRandomization(gym.Wrapper):
    """Re-samples physical parameters of the MuJoCo model at every reset.

    Pass either `dr` (random ranges, for training) or `fixed` (one Perturbation, for evaluation).
    """

    def __init__(self, env: gym.Env, dr: DRConfig | None = None, fixed: Perturbation | None = None,
                 seed: int | None = None):
        super().__init__(env)
        self.dr = dr if dr is not None else DRConfig.none()
        self.fixed = fixed
        self.rng = np.random.default_rng(seed)
        m = self.env.unwrapped.model
        self._nom_friction = m.geom_friction.copy()
        self._nom_mass = m.body_mass.copy()
        self._nom_gear = m.actuator_gear.copy()
        self._delay = 0
        self._obs_noise = 0.0
        self._action_buf: deque = deque()
        self.current = Perturbation()

    def _sample(self) -> Perturbation:
        if self.fixed is not None:
            return self.fixed
        u = self.rng.uniform
        return Perturbation(
            friction=u(*self.dr.friction),
            mass=u(*self.dr.mass),
            motor_strength=u(*self.dr.motor_strength),
            action_delay=int(self.rng.integers(0, self.dr.max_action_delay + 1)),
            obs_noise_std=self.dr.obs_noise_std,
        )

    def _apply(self, p: Perturbation) -> None:
        m = self.env.unwrapped.model
        m.geom_friction[:] = self._nom_friction * p.friction
        m.body_mass[:] = self._nom_mass * p.mass
        m.actuator_gear[:] = self._nom_gear * p.motor_strength
        self._delay = p.action_delay
        self._obs_noise = p.obs_noise_std
        self.current = p

    def _noisy(self, obs: np.ndarray) -> np.ndarray:
        if self._obs_noise > 0:
            obs = obs + self.rng.normal(0.0, self._obs_noise, size=obs.shape)
        return obs.astype(np.float32)

    def reset(self, **kwargs):
        self._apply(self._sample())
        obs, info = self.env.reset(**kwargs)
        zero = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self._action_buf = deque([zero] * self._delay, maxlen=self._delay + 1)
        info["perturbation"] = self.current
        return self._noisy(obs), info

    def step(self, action):
        # Latency: the action applied now is the one chosen `delay` steps ago.
        self._action_buf.append(np.asarray(action, dtype=np.float32))
        applied = self._action_buf.popleft()
        if self.dr.push_prob > 0 and self.rng.random() < self.dr.push_prob:
            data = self.env.unwrapped.data
            data.qvel[0] += self.rng.normal(0, self.dr.push_magnitude)
        obs, reward, terminated, truncated, info = self.env.step(applied)
        return self._noisy(obs), reward, terminated, truncated, info


def make_env(env_id: str, dr: DRConfig | None = None, fixed: Perturbation | None = None,
             seed: int = 0, render_mode: str | None = None):
    def thunk():
        env = gym.make(env_id, render_mode=render_mode)
        env = gym.wrappers.ClipAction(env)
        env = DynamicsRandomization(env, dr=dr, fixed=fixed, seed=seed)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env
    return thunk

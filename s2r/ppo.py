"""Proximal Policy Optimization (PPO) for continuous control, written from scratch.

Design follows the setup used for legged-robot RL: a Gaussian actor and a value
critic, Generalized Advantage Estimation (GAE), the clipped surrogate objective,
running observation normalization (saved with the policy, so it can be deployed),
and many parallel environments feeding each update.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn


class RunningMeanStd:
    """Tracks the running mean and variance of observations (Welford / parallel form)."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.mean, self.var, self.count = new_mean, m2 / total, total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor_mean(obs)
        return torch.distributions.Normal(mean, self.actor_logstd.expand_as(mean).exp())

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        d = self.dist(obs)
        action = d.mean if deterministic else d.sample()
        return action, d.log_prob(action).sum(-1), self.value(obs)


@dataclass
class PPOConfig:
    total_steps: int = 1_000_000
    num_envs: int = 8
    rollout_len: int = 256          # steps per env per update
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 10
    num_minibatches: int = 32
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    anneal_lr: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_gae(rewards, values, dones, last_value, last_done, gamma, lam):
    """Generalized Advantage Estimation.

    rewards, values, dones: [T, N]; last_value, last_done: [N].
    dones[t] marks that the observation at step t started a new episode.
    Returns (advantages, returns), each [T, N].
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        if t == T - 1:
            next_nonterminal, next_value = 1.0 - last_done, last_value
        else:
            next_nonterminal, next_value = 1.0 - dones[t + 1], values[t + 1]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        adv[t] = last_gae
    return adv, adv + values


def ppo_loss(agent: ActorCritic, obs, actions, old_logp, advantages, returns, cfg: PPOConfig):
    """Clipped surrogate objective + value loss. Returns (loss, stats dict)."""
    d = agent.dist(obs)
    logp = d.log_prob(actions).sum(-1)
    entropy = d.entropy().sum(-1).mean()
    log_ratio = logp - old_logp
    ratio = log_ratio.exp()

    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
    v_loss = 0.5 * ((agent.value(obs) - returns) ** 2).mean()
    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean().item()
        clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()
    return loss, {"pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": entropy.item(),
                  "approx_kl": approx_kl, "clipfrac": clipfrac}

"""Stress-test trained policies on dynamics they were never tuned for.

For each policy, run deterministic rollouts on a grid of friction x mass scales,
plus single-factor sweeps of motor strength, action latency and sensor noise.
This is a stand-in for "does it survive the real robot?".

  python scripts/eval_robustness.py --groups nominal dr --episodes 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2r.envs import Perturbation, make_env  # noqa: E402
from s2r.ppo import ActorCritic, RunningMeanStd  # noqa: E402

FRICTION = [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MASS = [0.6, 0.8, 1.0, 1.2, 1.4]
SWEEPS = {
    "motor_strength": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    "action_delay": [0, 1, 2, 3],
    "obs_noise_std": [0.0, 0.02, 0.05, 0.1],
}


def load_policy(run: str):
    ck = torch.load(Path("runs") / run / "policy.pt", weights_only=False)
    agent = ActorCritic(ck["obs_dim"], ck["act_dim"])
    agent.load_state_dict(ck["agent"])
    agent.eval()
    rms = RunningMeanStd((ck["obs_dim"],))
    rms.load_state_dict(ck["obs_rms"])
    return agent, rms, ck["env"]


def rollout(agent, rms, env_id: str, pert: Perturbation, episodes: int, seed: int = 123) -> float:
    env = make_env(env_id, fixed=pert, seed=seed)()
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                a, _, _ = agent.act(torch.as_tensor(rms.normalize(obs), dtype=torch.float32)[None], deterministic=True)
            obs, r, term, trunc, _ = env.step(a[0].numpy())
            total += r
            done = term or trunc
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def evaluate_run(run: str, episodes: int) -> dict:
    agent, rms, env_id = load_policy(run)
    grid = [[rollout(agent, rms, env_id, Perturbation(friction=f, mass=m), episodes)
             for f in FRICTION] for m in MASS]
    sweeps = {key: [rollout(agent, rms, env_id, Perturbation(**{key: v}), episodes) for v in values]
              for key, values in SWEEPS.items()}
    nominal = grid[MASS.index(1.0)][FRICTION.index(1.0)]
    flat = np.array(grid)
    print(f"{run:>12}: nominal {nominal:7.1f} | grid mean {flat.mean():7.1f} | "
          f"cells >= 1000: {(flat >= 1000).mean():4.0%}", flush=True)
    return {"env": env_id, "grid": grid, "sweeps": sweeps, "nominal_return": nominal}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["nominal", "dr"],
                   help="run-name prefixes; every runs/<group>_s<seed> folder is evaluated")
    p.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)

    results = {"friction": FRICTION, "mass": MASS, "sweeps": SWEEPS, "episodes": args.episodes, "groups": {}}
    for group in args.groups:
        runs = sorted(d.name for d in Path("runs").glob(f"{group}_s*") if (d / "policy.pt").exists())
        results["groups"][group] = {run: evaluate_run(run, args.episodes) for run in runs}

    for group, runs in results["groups"].items():
        grids = np.array([r["grid"] for r in runs.values()])          # [seeds, mass, friction]
        nom = np.array([r["nominal_return"] for r in runs.values()])
        print(f"{group:>8} ({len(runs)} seeds): nominal {nom.mean():7.1f} +/- {nom.std():5.1f} | "
              f"grid mean {grids.mean():7.1f} +/- {grids.mean(axis=(1, 2)).std():5.1f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/robustness.json").write_text(json.dumps(results, indent=2))
    print("saved results/robustness.json")


if __name__ == "__main__":
    main()

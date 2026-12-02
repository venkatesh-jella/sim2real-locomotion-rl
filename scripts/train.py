"""Train a PPO locomotion policy, with or without domain randomization.

  python scripts/train.py --env Hopper-v5 --run nominal
  python scripts/train.py --env Hopper-v5 --run dr --domain-rand
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2r.envs import DRConfig, make_env  # noqa: E402
from s2r.ppo import ActorCritic, PPOConfig, RunningMeanStd, compute_gae, ppo_loss  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--run", required=True, help="name of the output folder under runs/")
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    cfg = PPOConfig(total_steps=args.steps, num_envs=args.num_envs, seed=args.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    dr = DRConfig() if args.domain_rand else DRConfig.none()
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env, dr=dr, seed=cfg.seed * 1000 + i) for i in range(cfg.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    obs_dim = envs.single_observation_space.shape[0]
    act_dim = envs.single_action_space.shape[0]

    agent = ActorCritic(obs_dim, act_dim)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    obs_rms = RunningMeanStd((obs_dim,))
    ret_rms = RunningMeanStd(())          # reward scaling by the std of discounted returns
    disc_ret = np.zeros(cfg.num_envs)

    out = Path("runs") / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"env": args.env, "domain_rand": args.domain_rand, "dr": dr.__dict__, "ppo": cfg.to_dict()},
        indent=2, default=str))
    log = csv.writer(open(out / "progress.csv", "w", newline=""))
    log.writerow(["step", "mean_return", "mean_length", "pg_loss", "v_loss", "approx_kl", "entropy", "sps"])

    T, N = cfg.rollout_len, cfg.num_envs
    batch = T * N
    mb_size = batch // cfg.num_minibatches
    n_updates = cfg.total_steps // batch

    buf_obs = torch.zeros(T, N, obs_dim)
    buf_act = torch.zeros(T, N, act_dim)
    buf_logp = torch.zeros(T, N)
    buf_rew = torch.zeros(T, N)
    buf_done = torch.zeros(T, N)
    buf_val = torch.zeros(T, N)

    raw_obs, _ = envs.reset(seed=cfg.seed)
    obs_rms.update(raw_obs)
    done = torch.zeros(N)
    step, t0 = 0, time.time()
    recent_returns, recent_lengths = [], []

    for update in range(1, n_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1.0 - (update - 1) / n_updates)

        for t in range(T):
            obs = torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32)
            with torch.no_grad():
                action, logp, value = agent.act(obs)
            raw_obs_next, reward, term, trunc, info = envs.step(action.numpy())
            step += N

            # Bootstrap through time-limit truncation: the episode was cut, not failed.
            if trunc.any() and "final_obs" in info:
                for i in np.where(trunc)[0]:
                    fo = torch.as_tensor(obs_rms.normalize(info["final_obs"][i]), dtype=torch.float32)
                    with torch.no_grad():
                        reward[i] += cfg.gamma * agent.value(fo).item() * np.sqrt(ret_rms.var + 1e-8)

            disc_ret = disc_ret * cfg.gamma + reward
            ret_rms.update(disc_ret)
            scaled = reward / np.sqrt(ret_rms.var + 1e-8)
            ended = np.logical_or(term, trunc)
            disc_ret[ended] = 0.0

            buf_obs[t], buf_act[t], buf_logp[t], buf_val[t] = obs, action, logp, value
            buf_rew[t] = torch.as_tensor(np.clip(scaled, -10, 10), dtype=torch.float32)
            buf_done[t] = done
            done = torch.as_tensor(ended, dtype=torch.float32)

            ep_info = info.get("final_info", info)   # same-step autoreset nests stats in final_info
            if "episode" in ep_info:
                for i in np.where(ep_info["_episode"])[0]:
                    recent_returns.append(float(ep_info["episode"]["r"][i]))
                    recent_lengths.append(float(ep_info["episode"]["l"][i]))

            raw_obs = raw_obs_next
            obs_rms.update(raw_obs)

        with torch.no_grad():
            last_v = agent.value(torch.as_tensor(obs_rms.normalize(raw_obs), dtype=torch.float32))
        adv, ret = compute_gae(buf_rew, buf_val, buf_done, last_v, done, cfg.gamma, cfg.gae_lambda)

        b_obs, b_act = buf_obs.reshape(batch, obs_dim), buf_act.reshape(batch, act_dim)
        b_logp, b_adv, b_ret = buf_logp.reshape(-1), adv.reshape(-1), ret.reshape(-1)

        stop = False
        for _ in range(cfg.update_epochs):
            idx = torch.randperm(batch)
            for s in range(0, batch, mb_size):
                mb = idx[s:s + mb_size]
                loss, stats = ppo_loss(agent, b_obs[mb], b_act[mb], b_logp[mb], b_adv[mb], b_ret[mb], cfg)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
            if cfg.target_kl is not None and stats["approx_kl"] > cfg.target_kl:
                stop = True
            if stop:
                break

        sps = int(step / (time.time() - t0))
        mr = np.mean(recent_returns[-20:]) if recent_returns else float("nan")
        ml = np.mean(recent_lengths[-20:]) if recent_lengths else float("nan")
        log.writerow([step, round(mr, 2), round(ml, 1), round(stats["pg_loss"], 4), round(stats["v_loss"], 4),
                      round(stats["approx_kl"], 5), round(stats["entropy"], 3), sps])
        if update % 10 == 0 or update == n_updates:
            print(f"[{args.run}] step {step:>8} | return {mr:8.1f} | len {ml:6.1f} | {sps} steps/s", flush=True)
            torch.save({"agent": agent.state_dict(), "obs_rms": obs_rms.state_dict(), "env": args.env,
                        "obs_dim": obs_dim, "act_dim": act_dim, "domain_rand": args.domain_rand},
                       out / "policy.pt")

    envs.close()
    print(f"[{args.run}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

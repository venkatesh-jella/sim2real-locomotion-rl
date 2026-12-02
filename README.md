# sim2real-locomotion-rl

Reinforcement learning for legged locomotion, built around the main problem in robot learning: **a policy trained in simulation has to survive physics it has never seen.**

This repo trains walking policies with a from-scratch PPO implementation in MuJoCo, adds **domain randomization** (friction, mass, motor strength, sensor noise, control latency), and stress-tests the policies on dynamics outside training to measure the sim-to-real gap. It also includes the pieces around the policy on a real robot: **forward/inverse kinematics for retargeting human motion** onto a robot leg, and a **fixed-rate C++ PD control loop** that turns policy targets into joint torques.

## Results

Two PPO setups on MuJoCo **Hopper-v5**, **3 seeds each**, 1.5M environment steps per run, evaluated with 5 deterministic episodes per test condition.

| Metric (mean ± std across 3 seeds) | Nominal training | Domain randomization |
| --- | --- | --- |
| Return on the training dynamics | 3,217 ± 448 | 2,464 ± 951 |
| Mean return over a 7 x 5 friction x mass grid (34 of 35 cells unseen) | 727 ± 117 | **1,004 ± 63** (+38%) |
| Share of grid cells with return ≥ 1,000 | 17% | **40%** |
| Return with 1 control step of latency | 578 ± 165 | **1,348 ± 310** (2.3x) |
| Return with sensor noise std 0.05 | 659 ± 147 | **1,450 ± 273** (2.2x) |
| Return with motors at 80% strength | 467 ± 109 | **1,289 ± 269** (2.8x) |

**Finding:** a policy trained only on the nominal simulator is excellent on exactly those dynamics and collapses as soon as friction, mass, motor strength, latency or sensor noise change. Domain randomization trades some peak performance for a much wider operating range, and the gain held on every seed. That is the sim-to-real trade-off in miniature.

![Robustness heatmap](results/robustness_heatmap.png)

![Single-factor stress tests](results/robustness_sweeps.png)

![Learning curves](results/learning_curves.png)

The randomized policy's training curve is lower because each episode runs on harder, randomly perturbed dynamics; the fair comparison is the evaluation above, on identical test conditions.

**What did not work as well:** randomization made results more seed-sensitive at the nominal point (one randomized seed scored 1,121 there, against ~3,100 for the other two), and a single 3M-step randomized run was less stable than the 1.5M runs. Neither policy handles very low friction (0.3x) or two steps of latency; widening the randomization ranges, a curriculum, or giving the critic privileged information are the natural next steps.


## What's inside

| Path | What it does |
| --- | --- |
| `s2r/ppo.py` | PPO from scratch in PyTorch: Gaussian actor-critic, GAE, clipped objective, running observation normalization, reward scaling, KL early stopping |
| `s2r/envs.py` | `DynamicsRandomization` wrapper that rewrites the MuJoCo model at each reset: friction, body masses, actuator gear (motor strength), observation noise, action latency |
| `scripts/train.py` | Vectorized training (8 parallel envs), time-limit bootstrapping, CSV logging, checkpoints that include the normalizer so the policy can be deployed |
| `scripts/eval_robustness.py` | Deterministic rollouts over a friction x mass grid plus motor-strength, latency and sensor-noise sweeps |
| `s2r/kinematics.py` | Planar leg FK, analytic Jacobian, damped least-squares IK with joint limits and foot-orientation tracking, frame-by-frame motion retargeting |
| `scripts/retarget_demo.py` | Retargets a human gait cycle onto a robot leg with different proportions and joint limits |
| `cpp/pd_control_loop.cpp` | 1 kHz PD loop under a 50 Hz policy, no allocation in the loop, absolute-time scheduling, deadline-miss tracking |
| `tests/` | Unit tests: Jacobian vs. finite differences, IK accuracy and limits, GAE against a hand calculation, normalizer, randomization wrapper |

## Motion retargeting

Human motion data is a common source of natural movement for humanoid policies, but a human and a robot have different limb lengths and joint limits. `retarget()` scales the human foot trajectory to the robot's leg length, keeps the human foot pitch, and solves damped least-squares IK per frame, warm-started from the previous frame so the motion stays smooth.

![Retargeting](results/retarget.png)

On a 120-frame gait cycle, the robot foot tracks the scaled human foot path with a mean IK error of **0.01 mm** while staying inside the robot's joint limits (the knee only bends backward).

## Real-time control layer

On a robot, the learned policy usually outputs **target joint positions** at a low rate, and a high-rate PD loop converts them to torques: `tau = Kp (q_target - q) - Kd qdot`, clamped to motor limits. `cpp/pd_control_loop.cpp` runs this at 1 kHz under a 50 Hz policy on a simulated 3-joint leg, schedules on absolute time so jitter does not accumulate, and counts deadline misses.

```bash
g++ -O2 -std=c++17 cpp/pd_control_loop.cpp -o cpp/pd && ./cpp/pd
```

Example output: 2,000 ticks at 1 kHz, tracking RMS error about 0.07 rad on the simulated leg, with deadline misses reported (on a desktop OS, not a real-time kernel, a few misses are expected; on a robot this runs on a real-time thread).

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests

./run_seeds.sh   # or one run: python scripts/train.py --run dr_s0 --domain-rand --seed 0
python scripts/eval_robustness.py --groups nominal dr --episodes 5
python scripts/plot.py --groups nominal dr
python scripts/retarget_demo.py
```

Each 1.5M-step run takes about 10–12 minutes on one CPU core. Trained policies for all 6 runs are in `runs/`.

## Design notes

- **Why PPO:** stable on-policy updates that scale with many parallel simulators, which is the standard setup for locomotion on GPU simulators such as Isaac Lab and MuJoCo MJX.
- **Normalization ships with the policy:** the observation mean and variance are saved in the checkpoint, because a policy deployed without its exact normalizer sees different inputs than it was trained on.
- **Truncation vs. termination:** when an episode is cut by the time limit, the return is bootstrapped from the value of the final state instead of treating it as a fall.
- **Randomization is per episode:** physical parameters are resampled at every reset and held fixed during the episode, like a real robot whose properties differ from the simulator but don't change mid-walk.

## Next steps

- Asymmetric actor-critic: give the critic privileged simulator state (true friction, contact forces) while the actor sees only onboard sensing.
- Port to a humanoid model in Isaac Lab or MuJoCo MJX and train on GPU.
- Replace the synthetic gait with real motion-capture data (e.g. AMASS) and add a motion-imitation reward.
- System identification: fit simulator parameters to logged hardware data instead of only randomizing them.

## License

MIT

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2r.kinematics import PlanarChain, retarget, synthetic_gait  # noqa: E402


def test_forward_kinematics_straight_leg():
    leg = PlanarChain([0.4, 0.4])
    assert np.allclose(leg.end_effector(np.zeros(2)), [0.0, -0.8])


def test_jacobian_matches_finite_differences():
    leg = PlanarChain([0.45, 0.43, 0.10])
    q = np.array([0.3, -0.7, 0.2])
    J = leg.jacobian(q)
    eps = 1e-6
    for i in range(3):
        dq = np.zeros(3); dq[i] = eps
        fd = (leg.end_effector(q + dq) - leg.end_effector(q - dq)) / (2 * eps)
        assert np.allclose(J[:, i], fd, atol=1e-6)


def test_ik_reaches_reachable_target():
    leg = PlanarChain([0.45, 0.43, 0.10])
    target = leg.end_effector(np.array([0.4, -0.9, 0.1]))
    _, err = leg.inverse(target)
    assert err < 1e-3


def test_ik_respects_joint_limits():
    leg = PlanarChain([0.4, 0.4], joint_limits=[(-1.0, 1.0), (-1.6, 0.0)])
    q, _ = leg.inverse(np.array([0.3, -0.5]))
    assert -1.6 <= q[1] <= 0.0 and -1.0 <= q[0] <= 1.0


def test_retarget_tracks_scaled_foot_path():
    human = PlanarChain([0.45, 0.43, 0.10])
    robot = PlanarChain([0.38, 0.42, 0.08], joint_limits=[(-1.0, 1.0), (-1.6, 0.0), (-0.6, 0.6)])
    _, err = retarget(synthetic_gait(), human, robot)
    assert err.mean() < 5e-3


torch = pytest.importorskip("torch")


def test_gae_matches_hand_computation():
    from s2r.ppo import compute_gae
    r = torch.tensor([[1.0], [1.0]])
    v = torch.tensor([[0.5], [0.5]])
    d = torch.zeros(2, 1)
    adv, ret = compute_gae(r, v, d, last_value=torch.tensor([0.5]), last_done=torch.tensor([0.0]),
                           gamma=0.9, lam=1.0)
    # Monte Carlo with bootstrap: G1 = 1 + 0.9*0.5 = 1.45; G0 = 1 + 0.9*1.45 = 2.305
    assert torch.allclose(ret[:, 0], torch.tensor([2.305, 1.45]))
    assert torch.allclose(adv[:, 0], torch.tensor([1.805, 0.95]))


def test_running_mean_std():
    from s2r.ppo import RunningMeanStd
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, size=(5000, 4))
    rms = RunningMeanStd((4,))
    for chunk in np.split(x, 10):
        rms.update(chunk)
    assert np.allclose(rms.mean, x.mean(0), atol=1e-2)
    assert np.allclose(rms.var, x.var(0), atol=5e-2)


def test_domain_randomization_changes_model():
    gym = pytest.importorskip("gymnasium")
    from s2r.envs import DRConfig, DynamicsRandomization, Perturbation
    env = DynamicsRandomization(gym.make("Hopper-v5"), fixed=Perturbation(friction=2.0, mass=0.5))
    nominal_mass = env._nom_mass.copy()
    env.reset(seed=0)
    assert np.allclose(env.unwrapped.model.body_mass, nominal_mass * 0.5)
    env2 = DynamicsRandomization(gym.make("Hopper-v5"), dr=DRConfig(), seed=1)
    env2.reset(seed=0)
    assert 0.7 <= env2.current.mass <= 1.3

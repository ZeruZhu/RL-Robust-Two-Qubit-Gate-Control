from pathlib import Path

import numpy as np
import pytest

from walsh_rl.config import load_config
from walsh_rl.envs.two_qubit_env import TwoQubitWalshEnv
from walsh_rl.benchmarks import grape, fourier
from walsh_rl.benchmarks.continuous_adjoint import fidelity_gradient

ROOT = Path(__file__).resolve().parents[1]


def context():
    config = load_config(ROOT/"configs/cnot_segment.yaml")
    env = TwoQubitWalshEnv(config)
    env.reset(seed=920000)
    value = env.evaluate_physical_coefficients(env.base_physical_coefficients)["average_gate_fidelity"]
    return config, env, value


@pytest.mark.parametrize("bins", [14, 140])
def test_grape_reference_matches_walsh_simulator(bins):
    config, env, expected = context()
    pulse = grape.PulseMap(env.base_physical_coefficients, config, bins)
    dynamics = grape.Dynamics(config, env.target, bins)
    value, _, _ = dynamics.objective(pulse.physical(np.zeros(pulse.shape)),
                                     env.noise_sample.detuning[None], np.ones(1), gradient=False)
    assert abs(value-expected) < 1e-11


def test_crab_reference_and_adjoint():
    config, env, expected = context()
    pulse = fourier.FourierPulse(env.base_physical_coefficients, config, 2, 17, 920000)
    settings = dict(rtol=1e-10, atol=1e-12, points_per_period=8)
    dynamics = fourier.ContinuousDynamics(config, env.target, pulse, settings)
    zero = np.zeros(pulse.shape)
    value, _ = dynamics.objective(zero, env.noise_sample.detuning[None], np.ones(1))
    assert abs(value-expected) < 1e-8
    coefficients = np.random.default_rng(2).normal(0, 0.001, pulse.shape)
    nodes, weights = np.zeros((1, 2)), np.ones(1)
    adjoint_value, gradient = fidelity_gradient(dynamics, coefficients, nodes, weights, fourier.PTM_CONTROLS)
    direct = dynamics.objective(coefficients, nodes, weights)[0]
    assert abs(adjoint_value-direct) < 1e-8
    direction = np.random.default_rng(3).normal(size=pulse.shape)
    direction /= np.linalg.norm(direction)
    eps = 1e-5
    finite_difference = (dynamics.objective(coefficients+eps*direction, nodes, weights)[0]
                         - dynamics.objective(coefficients-eps*direction, nodes, weights)[0])/(2*eps)
    assert abs(finite_difference - np.sum(gradient*direction)) < 2e-6


def test_crab_reproduces_the_original_snapshot_code():
    """Values computed on 2026-12-03 with the frozen CRAB code that both paper runs imported.

    The original ``crab.py`` (SHA-256 91ebdb54...), its ``walsh_rl`` copy and the
    L-BFGS-B ``continuous_adjoint.py`` of the runs produced
    ``data/crab_original_reference.npz`` for random coefficients on two Fig. 7
    SU(4) tasks and the CNOT task (docs/provenance.md#crab-source).
    """
    from walsh_rl.benchmarks.continuous_adjoint import projection_pullback

    root = Path(__file__).resolve().parents[1]
    env = load_config(root / "configs/su4_segment.yaml")
    settings = load_config(root / "configs/benchmarks.yaml")["crab"]
    options = {key: settings[key] for key in ("rtol", "atol", "points_per_period")}
    with np.load(Path(__file__).parent / "data/crab_original_reference.npz") as stored:
        stored = dict(stored)
    for i, seed in enumerate(stored["seeds"]):
        pulse = fourier.FourierPulse(stored["bases"][i], env, settings["basis_size"], settings["basis_seed"], int(seed))
        dynamics = fourier.ContinuousDynamics(env, stored["targets"][i], pulse, options)
        coefficients = pulse.project(stored["thetas"][i])
        nodes, weights = grape.gaussian_ensemble(settings["detuning_std"], 3)
        value, gradient = fidelity_gradient(dynamics, coefficients, nodes, weights, fourier.PTM_CONTROLS)
        pullback = projection_pullback(pulse, stored["thetas"][i].ravel(), gradient, settings["projection_fd_step"])
        np.testing.assert_array_equal(pulse.omega, stored[f"omega_{i}"])
        for name, value_here in (("coefficients", coefficients),
                                 ("channels", dynamics.channels(coefficients, stored["detunings"][i])),
                                 ("objective", np.array(dynamics.objective(coefficients, nodes, weights))),
                                 ("gradient", np.concatenate(([value], np.ravel(gradient))))):
            np.testing.assert_allclose(value_here, stored[f"{name}_{i}"], rtol=0, atol=1e-13, err_msg=name)
        # central differences with step 1e-6 turn roundoff of 1e-15 into about 1e-9
        np.testing.assert_allclose(pullback, stored[f"pullback_{i}"], rtol=0, atol=1e-9, err_msg="pullback")

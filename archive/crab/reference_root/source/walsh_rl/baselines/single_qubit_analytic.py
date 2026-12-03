"""Noiseless analytic single-qubit baseline in the old polar control form."""

from __future__ import annotations

import numpy as np

from .. import quantum_ops as qops
from ..controls import (
    SingleQubitControlBounds,
    normalize_single_controls,
    single_hamiltonian_to_polar_controls,
)
from ..envs.single_qubit_env import SingleQubitWalshEnv


def _load_single_qubit_gate(gate: str | np.ndarray) -> np.ndarray:
    if isinstance(gate, str):
        return qops.gate_by_name(gate)
    return np.asarray(gate, dtype=np.complex128)


def analytic_single_qubit_coefficients(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Return full-Walsh coefficients with only the constant mode populated."""

    final_time = float(config.get("final_time", 35.5556e-9))
    num_modes = int(config.get("num_walsh_modes", 8))
    if target is None:
        target = _load_single_qubit_gate(config.get("target_gate", "X"))
    if initial is None:
        initial = _load_single_qubit_gate(config.get("initial_gate", "I"))
    residual = np.asarray(target, dtype=np.complex128) @ np.asarray(initial, dtype=np.complex128).conj().T
    hamiltonian = qops.constant_hamiltonian_for_unitary(residual, final_time)
    controls = single_hamiltonian_to_polar_controls(hamiltonian)
    coefficients = np.zeros((num_modes, 3), dtype=float)
    coefficients[0] = controls
    return coefficients


def analytic_single_qubit_actions(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    final_time = float(config.get("final_time", 35.5556e-9))
    bounds = SingleQubitControlBounds.from_config(config.get("control_bounds", {}), final_time)
    action_order = config.get("single_qubit_action_order", "alpha_gamma_phi")
    coefficients = analytic_single_qubit_coefficients(config, target=target, initial=initial)
    actions = np.zeros_like(coefficients)
    for index, row in enumerate(coefficients):
        actions[index] = normalize_single_controls(row, bounds, action_order)
    return np.clip(actions, -1.0, 1.0)


def run_single_qubit_baseline(config: dict) -> dict:
    eval_episodes = int(config.get("training", {}).get("eval_episodes", 1))
    has_random_targets = config.get("target_sampling") is not None or str(config.get("target_gate", "")).lower() in {
        "random_su2",
        "haar_su2",
    }
    if not config.get("noise", {}).get("enabled", False) and not has_random_targets:
        eval_episodes = 1

    infos = []
    envs = []
    coefficients_by_episode = []
    actions_by_episode = []
    base_seed = config.get("seed")
    for episode_index in range(eval_episodes):
        seed = None if base_seed is None else int(base_seed) + episode_index
        env = SingleQubitWalshEnv(config)
        env.reset(seed=seed)
        coefficients = analytic_single_qubit_coefficients(config, target=env.target, initial=env.initial)
        infos.append(env.evaluate_physical_coefficients(coefficients))
        envs.append(env)
        coefficients_by_episode.append(coefficients)
        actions_by_episode.append(analytic_single_qubit_actions(config, target=env.target, initial=env.initial))

    fidelities = np.array([info["fidelity"] for info in infos], dtype=float)
    average_gate_fidelities = np.array([info["average_gate_fidelity"] for info in infos], dtype=float)
    best_index = int(np.argmax(average_gate_fidelities))
    return {
        "system": "single_qubit",
        "target_gate": config.get("target_gate", "X"),
        "eval_episodes": eval_episodes,
        "final_fidelity": float(np.mean(fidelities)),
        "final_fidelity_std": float(np.std(fidelities)),
        "average_gate_fidelity": float(np.mean(average_gate_fidelities)),
        "average_gate_fidelity_std": float(np.std(average_gate_fidelities)),
        "best_episode_average_gate_fidelity": float(average_gate_fidelities[best_index]),
        "reward": float(np.mean([info["reward"] for info in infos])),
        "physical_coefficients": coefficients_by_episode[best_index],
        "normalized_actions": actions_by_episode[best_index],
        "final_operator": envs[best_index].current_operator,
        "noise_params": np.array([info["noise_params"] for info in infos], dtype=float),
        "target_unitaries": np.array([info["target_unitary"] for info in infos], dtype=np.complex128),
        "initial_unitaries": np.array([info["initial_unitary"] for info in infos], dtype=np.complex128),
        "eval_pulse_coefficients": np.array(coefficients_by_episode, dtype=float),
        "eval_final_fidelities": fidelities,
        "eval_average_gate_fidelities": average_gate_fidelities,
    }

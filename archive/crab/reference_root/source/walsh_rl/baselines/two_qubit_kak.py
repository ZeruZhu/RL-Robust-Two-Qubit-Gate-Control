"""Clean KAK decomposition helpers for two-qubit analytic baselines.

This module keeps the old implementation's mathematical idea: decompose the
target into local operations and a Cartan entangling block, then use that as
the analytic reference for noisy RL comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quantum_ops as qops
from ..controls import (
    TwoQubitControlBounds,
    normalize_direct_cartan_controls,
    normalize_kak_exchange_detuning_controls,
    normalize_kak_exchange_controls,
    single_hamiltonian_to_polar_controls,
)

C_MATRIX = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1]], dtype=float)
C_MATRIX_INV = np.linalg.inv(C_MATRIX)
B_MAGIC = 1 / np.sqrt(2) * np.array(
    [[1.0, 0, 0, 1j], [0, 1j, 1.0, 0], [0, 1j, -1.0, 0], [1.0, 0, 0, -1j]],
    dtype=np.complex128,
)
B_MAGIC_DAGGER = B_MAGIC.conj().T
KAK_EXCHANGE_MODELS = {"kak_exchange_27", "kak_exchange_detuning_33", "kak_exchange_33"}
KAK_EXCHANGE_DETUNING_MODELS = {"kak_exchange_detuning_33", "kak_exchange_33"}


@dataclass
class KAKDecomposition:
    phase_left: complex
    left_1: np.ndarray
    left_2: np.ndarray
    phase_right: complex
    right_1: np.ndarray
    right_2: np.ndarray
    c0: float
    c1: float
    c2: float


def _to_su(unitary: np.ndarray) -> np.ndarray:
    return unitary / np.linalg.det(unitary) ** (1 / unitary.shape[0])


def _decompose_one_qubit_product(unitary: np.ndarray) -> tuple[complex, np.ndarray, np.ndarray]:
    i, j = np.unravel_index(np.argmax(np.abs(unitary), axis=None), unitary.shape)

    def qubit_1_set(index: int) -> tuple[int, int]:
        return (1, 3) if index % 2 else (0, 2)

    def qubit_2_set(index: int) -> tuple[int, int]:
        return (0, 1) if index < 2 else (2, 3)

    u1 = _to_su(unitary[np.ix_(qubit_1_set(i), qubit_1_set(j))])
    u2 = _to_su(unitary[np.ix_(qubit_2_set(i), qubit_2_set(j))])
    phase = unitary[i, j] / (u1[i // 2, j // 2] * u2[i % 2, j % 2])
    return phase, u1, u2


def canonical_unitary(c0: float, c1: float, c2: float) -> np.ndarray:
    return qops.la.expm(0.5j * (c0 * qops.XX + c1 * qops.YY + c2 * qops.ZZ))


def canonical_decomposition(unitary: np.ndarray, rounding: int | None = 14) -> KAKDecomposition:
    unitary = _to_su(np.asarray(unitary, dtype=np.complex128))
    unitary_prime = B_MAGIC_DAGGER @ unitary @ B_MAGIC
    m_squared = unitary_prime.T @ unitary_prime
    if rounding is not None:
        m_squared = np.round(m_squared, rounding)

    eigenvalues, eigenvectors = np.linalg.eig(m_squared)
    if np.isclose(np.linalg.det(eigenvectors), -1):
        eigenvectors[:, 0] *= -1
    k2 = eigenvectors.conj().T
    a_diag = np.sqrt(eigenvalues)
    if np.isclose(np.prod(a_diag), -1):
        a_diag[0] *= -1
    a_matrix = np.diag(a_diag)
    k1 = unitary_prime @ k2.T @ a_matrix.conj().T

    left = B_MAGIC @ k1 @ B_MAGIC_DAGGER
    right = B_MAGIC @ k2 @ B_MAGIC_DAGGER
    phase_left, left_1, left_2 = _decompose_one_qubit_product(left)
    phase_right, right_1, right_2 = _decompose_one_qubit_product(right)

    theta_vec = np.angle(np.diag(a_matrix))[:3]
    a0, a1, a2 = C_MATRIX_INV @ theta_vec
    return KAKDecomposition(
        phase_left=phase_left,
        left_1=left_1,
        left_2=left_2,
        phase_right=phase_right,
        right_1=right_1,
        right_2=right_2,
        c0=float(2 * a1),
        c1=float(-2 * a0),
        c2=float(2 * a2),
    )


def reconstruct_kak(decomposition: KAKDecomposition) -> np.ndarray:
    left = decomposition.phase_left * np.kron(decomposition.left_1, decomposition.left_2)
    right = decomposition.phase_right * np.kron(decomposition.right_1, decomposition.right_2)
    canonical = canonical_unitary(decomposition.c0, decomposition.c1, decomposition.c2)
    return left @ canonical @ right


def exchange_coefficients_from_canonical(c0: float, c1: float, c2: float) -> np.ndarray:
    """Old-code coefficients for three exchange-like canonical segments."""

    return np.array(
        [
            0.5 * (c0 + c1 - c2),
            0.5 * (-c0 + c1 + c2),
            0.5 * (c0 - c1 + c2),
        ],
        dtype=float,
    )


def direct_cartan_coefficients(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Return direct-Cartan physical coefficients with only mode 0 populated."""

    segment_time = float(config.get("segment_time", config.get("final_time", 30.0e-9)))
    num_modes = int(config.get("num_walsh_modes", 2))
    if target is None:
        target = qops.gate_by_name(config.get("target_gate", "CZ"))
    if initial is None:
        initial = qops.gate_by_name(config.get("initial_gate", "II"))
    residual = np.asarray(target, dtype=np.complex128) @ np.asarray(initial, dtype=np.complex128).conj().T
    decomposition = canonical_decomposition(residual)

    right_1 = single_hamiltonian_to_polar_controls(
        qops.constant_hamiltonian_for_unitary(decomposition.right_1, segment_time)
    )
    right_2 = single_hamiltonian_to_polar_controls(
        qops.constant_hamiltonian_for_unitary(decomposition.right_2, segment_time)
    )
    left_1 = single_hamiltonian_to_polar_controls(
        qops.constant_hamiltonian_for_unitary(decomposition.left_1, segment_time)
    )
    left_2 = single_hamiltonian_to_polar_controls(
        qops.constant_hamiltonian_for_unitary(decomposition.left_2, segment_time)
    )
    b_xy, b_yz, b_zx = exchange_coefficients_from_canonical(
        decomposition.c0,
        decomposition.c1,
        decomposition.c2,
    )
    entangler = -np.array([b_xy, b_yz, b_zx], dtype=float) / (2.0 * segment_time)
    coefficients = np.zeros((num_modes, 15), dtype=float)
    coefficients[0] = np.concatenate([right_1, right_2, entangler, left_1, left_2])
    return coefficients


def direct_cartan_actions(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    segment_time = float(config.get("segment_time", config.get("final_time", 30.0e-9)))
    bounds = TwoQubitControlBounds.from_config(config.get("control_bounds", {}), segment_time)
    coefficients = direct_cartan_coefficients(config, target=target, initial=initial)
    actions = np.zeros_like(coefficients)
    for index, row in enumerate(coefficients):
        actions[index] = normalize_direct_cartan_controls(row, bounds)
    return np.clip(actions, -1.0, 1.0)


def _single_qubit_constant_controls(unitary: np.ndarray, segment_time: float) -> np.ndarray:
    return single_hamiltonian_to_polar_controls(
        qops.constant_hamiltonian_for_unitary(unitary, segment_time)
    )


def _write_kak_exchange_sq_block(
    coefficients: np.ndarray,
    offset: int,
    first_qubit_unitary: np.ndarray,
    second_qubit_unitary: np.ndarray,
    segment_time: float,
) -> None:
    first = _single_qubit_constant_controls(first_qubit_unitary, segment_time)
    second = _single_qubit_constant_controls(second_qubit_unitary, segment_time)
    coefficients[offset] = first[0]
    coefficients[offset + 1] = second[0]
    coefficients[offset + 2] = first[1]
    coefficients[offset + 3] = second[1]
    coefficients[offset + 4] = first[2]
    coefficients[offset + 5] = second[2]


def kak_exchange_coefficients(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Return 7-segment KAK-exchange physical coefficients with W0 populated."""

    segment_time = float(config.get("segment_time", 10.0e-9))
    num_modes = int(config.get("num_walsh_modes", 2))
    if target is None:
        target = qops.gate_by_name(config.get("target_gate", "CZ"))
    if initial is None:
        initial = qops.gate_by_name(config.get("initial_gate", "II"))
    residual = np.asarray(target, dtype=np.complex128) @ np.asarray(initial, dtype=np.complex128).conj().T
    decomposition = canonical_decomposition(residual)

    h_gate = qops.H_GATE
    convention = str(
        config.get("kak_exchange_basis_convention", "current")
    ).strip().lower().replace("-", "_")
    if convention in {"current", "h_hsh"}:
        middle_1 = h_gate
        middle_2 = qops.H_GATE @ qops.S_GATE @ qops.H_GATE
        left_frame = qops.S_DAGGER @ qops.H_GATE
    elif convention in {"coworker", "coworker_exchange_compiled", "exchange_compiled"}:
        # Match the alternate exchange compiler: H, Rx(-pi/2) H, then
        # absorb Rx(pi/2) into the target-dependent left KAK layer.
        v_zx = qops.la.expm(-0.25j * np.pi * qops.X)
        middle_1 = h_gate.conj().T
        middle_2 = v_zx.conj().T @ h_gate
        left_frame = v_zx
    else:
        raise ValueError(
            "kak_exchange_basis_convention must be 'current' or "
            "'coworker_exchange_compiled'"
        )
    b1, b2, b3 = exchange_coefficients_from_canonical(
        decomposition.c0,
        decomposition.c1,
        decomposition.c2,
    )

    if config.get("control_model") in KAK_EXCHANGE_DETUNING_MODELS:
        coefficient_dim = 33
        sq_offsets = (0, 9, 18, 27)
        tq_indices = (6, 15, 24)
    else:
        coefficient_dim = 27
        sq_offsets = (0, 7, 14, 21)
        tq_indices = (6, 13, 20)

    row = np.zeros(coefficient_dim, dtype=float)
    _write_kak_exchange_sq_block(row, sq_offsets[0], decomposition.right_1, decomposition.right_2, segment_time)
    row[tq_indices[0]] = -b1 / (2.0 * segment_time)
    _write_kak_exchange_sq_block(row, sq_offsets[1], middle_1, middle_1, segment_time)
    row[tq_indices[1]] = -b2 / (2.0 * segment_time)
    _write_kak_exchange_sq_block(row, sq_offsets[2], middle_2, middle_2, segment_time)
    row[tq_indices[2]] = -b3 / (2.0 * segment_time)
    _write_kak_exchange_sq_block(
        row,
        sq_offsets[3],
        decomposition.left_1 @ left_frame,
        decomposition.left_2 @ left_frame,
        segment_time,
    )

    coefficients = np.zeros((num_modes, coefficient_dim), dtype=float)
    coefficients[0] = row
    return coefficients


def kak_exchange_actions(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    segment_time = float(config.get("segment_time", 10.0e-9))
    bounds = TwoQubitControlBounds.from_config(config.get("control_bounds", {}), segment_time)
    coefficients = kak_exchange_coefficients(config, target=target, initial=initial)
    actions = np.zeros_like(coefficients)
    for index, row in enumerate(coefficients):
        if config.get("control_model") in KAK_EXCHANGE_DETUNING_MODELS:
            actions[index] = normalize_kak_exchange_detuning_controls(row, bounds)
        else:
            actions[index] = normalize_kak_exchange_controls(row, bounds)
    return np.clip(actions, -1.0, 1.0)


def analytic_two_qubit_coefficients(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    if config.get("control_model") in KAK_EXCHANGE_MODELS:
        return kak_exchange_coefficients(config, target=target, initial=initial)
    return direct_cartan_coefficients(config, target=target, initial=initial)


def analytic_two_qubit_actions(
    config: dict,
    target: np.ndarray | None = None,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    if config.get("control_model") in KAK_EXCHANGE_MODELS:
        return kak_exchange_actions(config, target=target, initial=initial)
    return direct_cartan_actions(config, target=target, initial=initial)


def run_two_qubit_direct_cartan_baseline(config: dict) -> dict:
    from ..envs.two_qubit_env import TwoQubitWalshEnv

    eval_episodes = int(config.get("training", {}).get("eval_episodes", 1))
    if not config.get("noise", {}).get("enabled", False):
        eval_episodes = 1

    infos = []
    envs = []
    coefficients_by_episode = []
    actions_by_episode = []
    control_error_by_episode = []
    effective_coefficients_by_episode = []
    training_config = config.get("training", {})
    eval_seed_start = training_config.get("eval_seed_start")
    base_seed = eval_seed_start if eval_seed_start is not None else config.get("seed")
    for episode_index in range(eval_episodes):
        seed = None if base_seed is None else int(base_seed) + episode_index
        env = TwoQubitWalshEnv(config)
        env.reset(seed=seed)
        coefficients = analytic_two_qubit_coefficients(config, target=env.target, initial=env.initial)
        info = env.evaluate_physical_coefficients(coefficients)
        infos.append(info)
        envs.append(env)
        coefficients_by_episode.append(coefficients)
        actions_by_episode.append(analytic_two_qubit_actions(config, target=env.target, initial=env.initial))
        control_error_by_episode.append(info.get("control_error_coefficients", np.zeros_like(coefficients)))
        effective_coefficients_by_episode.append(info.get("effective_physical_coefficients", coefficients))

    fidelities = np.array([info["fidelity"] for info in infos], dtype=float)
    average_gate_fidelities = np.array([info["average_gate_fidelity"] for info in infos], dtype=float)
    best_index = int(np.argmax(average_gate_fidelities))
    decomposition = canonical_decomposition(
        np.asarray(config.get("target_unitary", envs[best_index].target), dtype=np.complex128)
        @ envs[best_index].initial.conj().T
    )
    return {
        "system": "two_qubit",
        "control_model": config.get("control_model", "direct_cartan_15"),
        "target_gate": config.get("target_gate", "CZ"),
        "eval_episodes": eval_episodes,
        "final_fidelity": float(np.mean(fidelities)),
        "final_fidelity_std": float(np.std(fidelities)),
        "average_gate_fidelity": float(np.mean(average_gate_fidelities)),
        "average_gate_fidelity_std": float(np.std(average_gate_fidelities)),
        "best_episode_average_gate_fidelity": float(average_gate_fidelities[best_index]),
        "reward": float(np.mean([info["reward"] for info in infos])),
        "physical_coefficients": coefficients_by_episode[best_index],
        "analytic_coefficients": coefficients_by_episode[best_index],
        "normalized_actions": actions_by_episode[best_index],
        "pulse_time_bins": np.linspace(
            0.0,
            envs[best_index].final_time,
            len(envs[best_index].pulse_hamiltonian_bins()) + 1,
        ),
        "final_operator": envs[best_index].current_operator,
        "noise_params": np.array([info["noise_params"] for info in infos], dtype=float),
        "target_unitaries": np.array([info["target_unitary"] for info in infos], dtype=np.complex128),
        "initial_unitaries": np.array([info["initial_unitary"] for info in infos], dtype=np.complex128),
        "eval_pulse_coefficients": np.array(coefficients_by_episode, dtype=float),
        "eval_control_error_coefficients": np.array(control_error_by_episode, dtype=float),
        "eval_effective_pulse_coefficients": np.array(effective_coefficients_by_episode, dtype=float),
        "eval_final_fidelities": fidelities,
        "eval_average_gate_fidelities": average_gate_fidelities,
        "canonical_parameters": np.array([decomposition.c0, decomposition.c1, decomposition.c2], dtype=float),
        "exchange_coefficients": exchange_coefficients_from_canonical(
            decomposition.c0,
            decomposition.c1,
            decomposition.c2,
        ),
    }


def run_two_qubit_kak_baseline(config: dict) -> dict:
    if config.get("control_model") in {"direct_cartan_15", *KAK_EXCHANGE_MODELS}:
        return run_two_qubit_direct_cartan_baseline(config)
    if config.get("noise", {}).get("enabled", False):
        raise NotImplementedError(
            "Noisy two-qubit KAK propagation is not implemented yet; "
            "use this baseline only with noise.enabled=false."
        )
    target = qops.gate_by_name(config.get("target_gate", "CZ"))
    decomposition = canonical_decomposition(target)
    reconstructed = reconstruct_kak(decomposition)
    fidelity = qops.unitary_fidelity(target, reconstructed)
    average_gate_fidelity = qops.average_gate_fidelity_from_unitary_fidelity(fidelity, 4)
    return {
        "system": "two_qubit",
        "target_gate": config.get("target_gate", "CZ"),
        "final_fidelity": fidelity,
        "average_gate_fidelity": average_gate_fidelity,
        "canonical_parameters": np.array([decomposition.c0, decomposition.c1, decomposition.c2]),
        "exchange_coefficients": exchange_coefficients_from_canonical(
            decomposition.c0, decomposition.c1, decomposition.c2
        ),
        "final_operator": reconstructed,
    }

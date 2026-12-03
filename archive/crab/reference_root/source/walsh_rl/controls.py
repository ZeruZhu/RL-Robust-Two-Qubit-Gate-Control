"""Control parameterizations for Walsh coefficients."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import quantum_ops as qops


@dataclass(frozen=True)
class SingleQubitControlBounds:
    alpha_max: float
    gamma_max: float
    gamma_phase_max: float

    @classmethod
    def from_config(cls, config: dict, final_time: float) -> "SingleQubitControlBounds":
        return cls(
            alpha_max=float(config.get("alpha_max", 0.05e9)),
            gamma_max=float(config.get("gamma_max", 1.8 * np.pi / final_time)),
            gamma_phase_max=float(config.get("gamma_phase_max", 1.1675 * np.pi)),
        )


@dataclass(frozen=True)
class TwoQubitControlBounds:
    alpha_max: float
    gamma_max: float
    gamma_phase_max: float
    g_eff_max: float

    @classmethod
    def from_config(cls, config: dict, final_time: float) -> "TwoQubitControlBounds":
        pi_freq = np.pi / final_time
        return cls(
            alpha_max=float(config.get("alpha_max", pi_freq / 2)),
            gamma_max=float(config.get("gamma_max", pi_freq / 2)),
            gamma_phase_max=float(config.get("gamma_phase_max", np.pi)),
            g_eff_max=float(config.get("g_eff_max", pi_freq / 2)),
        )


def direct_cartan_action_dim() -> int:
    return 15


def kak_exchange_action_dim() -> int:
    return 27


def kak_exchange_detuning_action_dim() -> int:
    return 33


def scale_single_action(
    action: np.ndarray,
    bounds: SingleQubitControlBounds,
    action_order: str = "alpha_gamma_phi",
) -> np.ndarray:
    """Map a normalized single-qubit action to physical ``[alpha, gamma, phi]`` controls."""

    action = np.asarray(action, dtype=float)
    if action.shape != (3,):
        raise ValueError(f"single-qubit action must have shape (3,), got {action.shape}")
    if action_order == "alpha_gamma_phi":
        alpha = bounds.alpha_max * action[0]
        gamma = 0.5 * bounds.gamma_max * (action[1] + 1.0)
        phi = bounds.gamma_phase_max * action[2]
    elif action_order == "gamma_phase_alpha":
        gamma = 0.5 * bounds.gamma_max * (action[0] + 1.0)
        phi = bounds.gamma_phase_max * action[1]
        alpha = bounds.alpha_max * action[2]
    else:
        raise ValueError("action_order must be 'alpha_gamma_phi' or 'gamma_phase_alpha'")
    return np.array([alpha, gamma, phi], dtype=float)


def normalize_single_controls(
    controls: np.ndarray,
    bounds: SingleQubitControlBounds,
    action_order: str = "alpha_gamma_phi",
) -> np.ndarray:
    controls = np.asarray(controls, dtype=float)
    alpha, gamma, phi = controls
    if action_order == "alpha_gamma_phi":
        return np.array(
            [
                alpha / bounds.alpha_max,
                2.0 * gamma / bounds.gamma_max - 1.0,
                phi / bounds.gamma_phase_max,
            ],
            dtype=float,
        )
    if action_order == "gamma_phase_alpha":
        return np.array(
            [
                2.0 * gamma / bounds.gamma_max - 1.0,
                phi / bounds.gamma_phase_max,
                alpha / bounds.alpha_max,
            ],
            dtype=float,
        )
    raise ValueError("action_order must be 'alpha_gamma_phi' or 'gamma_phase_alpha'")


def single_qubit_hamiltonian(alpha: float, gamma: float, phi: float, detuning: float = 0.0) -> np.ndarray:
    return (detuning + alpha) * qops.Z + gamma * (np.cos(phi) * qops.X + np.sin(phi) * qops.Y)


def single_hamiltonian_to_polar_controls(hamiltonian: np.ndarray) -> np.ndarray:
    hamiltonian = np.asarray(hamiltonian, dtype=np.complex128)
    alpha = float(np.real(np.trace(hamiltonian @ qops.Z) / 2.0))
    x_component = float(np.real(np.trace(hamiltonian @ qops.X) / 2.0))
    y_component = float(np.real(np.trace(hamiltonian @ qops.Y) / 2.0))
    gamma = float(np.hypot(x_component, y_component))
    phi = float(np.arctan2(y_component, x_component)) if gamma > 0 else 0.0
    return np.array([alpha, gamma, phi], dtype=float)


def scale_two_qubit_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to ``[a1, g1, p1, a2, g2, p2, g_eff]``."""

    action = np.asarray(action, dtype=float)
    if action.shape != (7,):
        raise ValueError(f"two-qubit action must have shape (7,), got {action.shape}")
    return np.array(
        [
            bounds.alpha_max * action[0],
            0.5 * bounds.gamma_max * (action[1] + 1.0),
            bounds.gamma_phase_max * action[2],
            bounds.alpha_max * action[3],
            0.5 * bounds.gamma_max * (action[4] + 1.0),
            bounds.gamma_phase_max * action[5],
            bounds.g_eff_max * action[6],
        ],
        dtype=float,
    )


def scale_direct_cartan_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to direct-Cartan physical coefficients.

    Layout:
    ``[r_a1, r_g1, r_p1, r_a2, r_g2, r_p2, e_xy, e_yz, e_zx,
    l_a1, l_g1, l_p1, l_a2, l_g2, l_p2]``.
    """

    action = np.asarray(action, dtype=float)
    if action.shape != (direct_cartan_action_dim(),):
        raise ValueError(f"direct-Cartan action must have shape {(direct_cartan_action_dim(),)}, got {action.shape}")
    return np.array(
        [
            bounds.alpha_max * action[0],
            0.5 * bounds.gamma_max * (action[1] + 1.0),
            bounds.gamma_phase_max * action[2],
            bounds.alpha_max * action[3],
            0.5 * bounds.gamma_max * (action[4] + 1.0),
            bounds.gamma_phase_max * action[5],
            bounds.g_eff_max * action[6],
            bounds.g_eff_max * action[7],
            bounds.g_eff_max * action[8],
            bounds.alpha_max * action[9],
            0.5 * bounds.gamma_max * (action[10] + 1.0),
            bounds.gamma_phase_max * action[11],
            bounds.alpha_max * action[12],
            0.5 * bounds.gamma_max * (action[13] + 1.0),
            bounds.gamma_phase_max * action[14],
        ],
        dtype=float,
    )


def scale_direct_cartan_residual_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to centered direct-Cartan residual coefficients."""

    action = np.asarray(action, dtype=float)
    if action.shape != (direct_cartan_action_dim(),):
        raise ValueError(f"direct-Cartan action must have shape {(direct_cartan_action_dim(),)}, got {action.shape}")
    scales = np.array(
        [
            bounds.alpha_max,
            bounds.gamma_max,
            bounds.gamma_phase_max,
            bounds.alpha_max,
            bounds.gamma_max,
            bounds.gamma_phase_max,
            bounds.g_eff_max,
            bounds.g_eff_max,
            bounds.g_eff_max,
            bounds.alpha_max,
            bounds.gamma_max,
            bounds.gamma_phase_max,
            bounds.alpha_max,
            bounds.gamma_max,
            bounds.gamma_phase_max,
        ],
        dtype=float,
    )
    return scales * action


def normalize_direct_cartan_controls(controls: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    controls = np.asarray(controls, dtype=float)
    if controls.shape != (direct_cartan_action_dim(),):
        raise ValueError(f"direct-Cartan controls must have shape {(direct_cartan_action_dim(),)}, got {controls.shape}")
    return np.array(
        [
            controls[0] / bounds.alpha_max,
            2.0 * controls[1] / bounds.gamma_max - 1.0,
            controls[2] / bounds.gamma_phase_max,
            controls[3] / bounds.alpha_max,
            2.0 * controls[4] / bounds.gamma_max - 1.0,
            controls[5] / bounds.gamma_phase_max,
            controls[6] / bounds.g_eff_max,
            controls[7] / bounds.g_eff_max,
            controls[8] / bounds.g_eff_max,
            controls[9] / bounds.alpha_max,
            2.0 * controls[10] / bounds.gamma_max - 1.0,
            controls[11] / bounds.gamma_phase_max,
            controls[12] / bounds.alpha_max,
            2.0 * controls[13] / bounds.gamma_max - 1.0,
            controls[14] / bounds.gamma_phase_max,
        ],
        dtype=float,
    )


def scale_kak_exchange_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to the 7-segment KAK-exchange physical layout.

    Layout:
    ``[sq1_a1, sq1_a2, sq1_g1, sq1_g2, sq1_p1, sq1_p2, tq1_g,
    sq2_a1, sq2_a2, ..., tq2_g, sq3..., tq3_g, sq4_a1, ..., sq4_p2]``.
    """

    action = np.asarray(action, dtype=float)
    if action.shape != (kak_exchange_action_dim(),):
        raise ValueError(f"KAK-exchange action must have shape {(kak_exchange_action_dim(),)}, got {action.shape}")
    controls = np.zeros(kak_exchange_action_dim(), dtype=float)
    for offset in (0, 7, 14, 21):
        controls[offset] = bounds.alpha_max * action[offset]
        controls[offset + 1] = bounds.alpha_max * action[offset + 1]
        controls[offset + 2] = 0.5 * bounds.gamma_max * (action[offset + 2] + 1.0)
        controls[offset + 3] = 0.5 * bounds.gamma_max * (action[offset + 3] + 1.0)
        controls[offset + 4] = bounds.gamma_phase_max * action[offset + 4]
        controls[offset + 5] = bounds.gamma_phase_max * action[offset + 5]
    for index in (6, 13, 20):
        controls[index] = bounds.g_eff_max * action[index]
    return controls


def scale_kak_exchange_residual_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to centered residuals for the KAK-exchange layout."""

    action = np.asarray(action, dtype=float)
    if action.shape != (kak_exchange_action_dim(),):
        raise ValueError(f"KAK-exchange action must have shape {(kak_exchange_action_dim(),)}, got {action.shape}")
    scales = np.zeros(kak_exchange_action_dim(), dtype=float)
    for offset in (0, 7, 14, 21):
        scales[offset] = bounds.alpha_max
        scales[offset + 1] = bounds.alpha_max
        scales[offset + 2] = bounds.gamma_max
        scales[offset + 3] = bounds.gamma_max
        scales[offset + 4] = bounds.gamma_phase_max
        scales[offset + 5] = bounds.gamma_phase_max
    for index in (6, 13, 20):
        scales[index] = bounds.g_eff_max
    return scales * action


def normalize_kak_exchange_controls(controls: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    controls = np.asarray(controls, dtype=float)
    if controls.shape != (kak_exchange_action_dim(),):
        raise ValueError(f"KAK-exchange controls must have shape {(kak_exchange_action_dim(),)}, got {controls.shape}")
    actions = np.zeros(kak_exchange_action_dim(), dtype=float)
    for offset in (0, 7, 14, 21):
        actions[offset] = controls[offset] / bounds.alpha_max
        actions[offset + 1] = controls[offset + 1] / bounds.alpha_max
        actions[offset + 2] = 2.0 * controls[offset + 2] / bounds.gamma_max - 1.0
        actions[offset + 3] = 2.0 * controls[offset + 3] / bounds.gamma_max - 1.0
        actions[offset + 4] = controls[offset + 4] / bounds.gamma_phase_max
        actions[offset + 5] = controls[offset + 5] / bounds.gamma_phase_max
    for index in (6, 13, 20):
        actions[index] = controls[index] / bounds.g_eff_max
    return actions.astype(float)


def scale_kak_exchange_detuning_action(action: np.ndarray, bounds: TwoQubitControlBounds) -> np.ndarray:
    """Map normalized action to the KAK-exchange layout with TQ Z controls.

    Layout:
    ``[sq1_a1, sq1_a2, sq1_g1, sq1_g2, sq1_p1, sq1_p2, tq1_g, tq1_a1, tq1_a2,
    sq2_a1, ..., tq2_g, tq2_a1, tq2_a2, sq3..., tq3_g, tq3_a1, tq3_a2,
    sq4_a1, sq4_a2, sq4_g1, sq4_g2, sq4_p1, sq4_p2]``.
    """

    action = np.asarray(action, dtype=float)
    if action.shape != (kak_exchange_detuning_action_dim(),):
        raise ValueError(
            "KAK-exchange-detuning action must have shape "
            f"{(kak_exchange_detuning_action_dim(),)}, got {action.shape}"
        )
    controls = np.zeros(kak_exchange_detuning_action_dim(), dtype=float)
    for offset in (0, 9, 18, 27):
        controls[offset] = bounds.alpha_max * action[offset]
        controls[offset + 1] = bounds.alpha_max * action[offset + 1]
        controls[offset + 2] = 0.5 * bounds.gamma_max * (action[offset + 2] + 1.0)
        controls[offset + 3] = 0.5 * bounds.gamma_max * (action[offset + 3] + 1.0)
        controls[offset + 4] = bounds.gamma_phase_max * action[offset + 4]
        controls[offset + 5] = bounds.gamma_phase_max * action[offset + 5]
    for index in (6, 15, 24):
        controls[index] = bounds.g_eff_max * action[index]
    for index in (7, 8, 16, 17, 25, 26):
        controls[index] = bounds.alpha_max * action[index]
    return controls


def scale_kak_exchange_detuning_residual_action(
    action: np.ndarray,
    bounds: TwoQubitControlBounds,
) -> np.ndarray:
    """Map normalized action to centered residuals for KAK exchange plus TQ Z controls."""

    action = np.asarray(action, dtype=float)
    if action.shape != (kak_exchange_detuning_action_dim(),):
        raise ValueError(
            "KAK-exchange-detuning action must have shape "
            f"{(kak_exchange_detuning_action_dim(),)}, got {action.shape}"
        )
    scales = np.zeros(kak_exchange_detuning_action_dim(), dtype=float)
    for offset in (0, 9, 18, 27):
        scales[offset] = bounds.alpha_max
        scales[offset + 1] = bounds.alpha_max
        scales[offset + 2] = bounds.gamma_max
        scales[offset + 3] = bounds.gamma_max
        scales[offset + 4] = bounds.gamma_phase_max
        scales[offset + 5] = bounds.gamma_phase_max
    for index in (6, 15, 24):
        scales[index] = bounds.g_eff_max
    for index in (7, 8, 16, 17, 25, 26):
        scales[index] = bounds.alpha_max
    return scales * action


def normalize_kak_exchange_detuning_controls(
    controls: np.ndarray,
    bounds: TwoQubitControlBounds,
) -> np.ndarray:
    controls = np.asarray(controls, dtype=float)
    if controls.shape != (kak_exchange_detuning_action_dim(),):
        raise ValueError(
            "KAK-exchange-detuning controls must have shape "
            f"{(kak_exchange_detuning_action_dim(),)}, got {controls.shape}"
        )
    actions = np.zeros(kak_exchange_detuning_action_dim(), dtype=float)
    for offset in (0, 9, 18, 27):
        actions[offset] = controls[offset] / bounds.alpha_max
        actions[offset + 1] = controls[offset + 1] / bounds.alpha_max
        actions[offset + 2] = 2.0 * controls[offset + 2] / bounds.gamma_max - 1.0
        actions[offset + 3] = 2.0 * controls[offset + 3] / bounds.gamma_max - 1.0
        actions[offset + 4] = controls[offset + 4] / bounds.gamma_phase_max
        actions[offset + 5] = controls[offset + 5] / bounds.gamma_phase_max
    for index in (6, 15, 24):
        actions[index] = controls[index] / bounds.g_eff_max
    for index in (7, 8, 16, 17, 25, 26):
        actions[index] = controls[index] / bounds.alpha_max
    return actions.astype(float)


def two_qubit_local_hamiltonian(
    alpha1: float,
    gamma1: float,
    phi1: float,
    alpha2: float,
    gamma2: float,
    phi2: float,
    detuning1: float = 0.0,
    detuning2: float = 0.0,
) -> np.ndarray:
    local_1 = (detuning1 + alpha1) * qops.Z1 + gamma1 * (np.cos(phi1) * qops.X1 + np.sin(phi1) * qops.Y1)
    local_2 = (detuning2 + alpha2) * qops.Z2 + gamma2 * (np.cos(phi2) * qops.X2 + np.sin(phi2) * qops.Y2)
    return local_1 + local_2


def direct_cartan_entangler_hamiltonian(
    e_xy: float,
    e_yz: float,
    e_zx: float,
    detuning1: float = 0.0,
    detuning2: float = 0.0,
) -> np.ndarray:
    detuning_terms = detuning1 * qops.Z1 + detuning2 * qops.Z2
    return (
        detuning_terms
        + e_xy * qops.EXCHANGE_XX_YY
        + e_yz * qops.EXCHANGE_YY_ZZ
        + e_zx * qops.EXCHANGE_ZZ_XX
    )


def two_qubit_hamiltonian(
    alpha1: float,
    gamma1: float,
    phi1: float,
    alpha2: float,
    gamma2: float,
    phi2: float,
    g_eff: float,
    detuning1: float = 0.0,
    detuning2: float = 0.0,
) -> np.ndarray:
    return (
        two_qubit_local_hamiltonian(
            alpha1,
            gamma1,
            phi1,
            alpha2,
            gamma2,
            phi2,
            detuning1=detuning1,
            detuning2=detuning2,
        )
        + g_eff * qops.EXCHANGE_XX_YY
    )

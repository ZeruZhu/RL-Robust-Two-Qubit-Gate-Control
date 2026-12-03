"""Single-qubit full-Walsh gate-control environment."""

from __future__ import annotations

import numpy as np

from .. import quantum_ops as qops
from .._compat import EnvBase, spaces
from ..controls import (
    SingleQubitControlBounds,
    scale_single_action,
    single_qubit_hamiltonian,
)
from ..noise import MarkovianNoiseModel, single_qubit_jump_ops
from ..rewards import log_infidelity_reward, old_progress_reward
from ..walsh_basis import walsh_basis


class SingleQubitWalshEnv(EnvBase):
    """One Walsh coefficient ``[alpha, gamma, phi]`` is selected per step."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = config or {}
        self.final_time = float(self.config.get("final_time", 35.5556e-9))
        self.num_walsh_modes = int(self.config.get("num_walsh_modes", 8))
        self.num_time_bins = int(self.config.get("num_time_bins", self.num_walsh_modes))
        self.walsh_order = self.config.get("walsh_order", "sequency")
        self.basis = walsh_basis(self.num_walsh_modes, self.num_time_bins, self.walsh_order)
        self.bounds = SingleQubitControlBounds.from_config(
            self.config.get("control_bounds", {}), self.final_time
        )
        requested_reward_mode = self.config.get("reward_mode", "log_infidelity")
        if requested_reward_mode == "old_progress" and "single_qubit_action_order" not in self.config:
            raise ValueError(
                "old_progress single-qubit configs must explicitly set single_qubit_action_order; "
                "use 'gamma_phase_alpha' for old relaqs-style ablations"
            )
        self.action_order = self.config.get("single_qubit_action_order", "alpha_gamma_phi")
        if self.action_order not in {"alpha_gamma_phi", "gamma_phase_alpha"}:
            raise ValueError("single_qubit_action_order must be 'alpha_gamma_phi' or 'gamma_phase_alpha'")
        self.target_config = self.config.get("target_gate", "X")
        self.target_sampling = self._target_sampling_mode(self.target_config, self.config.get("target_sampling"))
        self.fixed_target = None if self.target_sampling else self._load_gate(self.target_config)
        self.target = self.fixed_target.copy() if self.fixed_target is not None else qops.I2.copy()
        self.initial = self._load_gate(self.config.get("initial_gate", "I"))
        self.noise_observability = self._normalize_noise_observability(
            self.config.get("noise_observability", "hidden")
        )
        self.noise_model = MarkovianNoiseModel(1, self.config.get("noise", {"enabled": False}))
        self.use_superoperator = self.noise_model.enabled
        self.reward_eps = float(self.config.get("reward_eps", 1e-12))
        self.reward_mode = requested_reward_mode
        if self.reward_mode not in {"log_infidelity", "old_progress"}:
            raise ValueError("reward_mode must be 'log_infidelity' or 'old_progress'")
        self.horizon_end = self.config.get("horizon_end", "terminated")
        if self.horizon_end not in {"terminated", "truncated"}:
            raise ValueError("horizon_end must be 'terminated' or 'truncated'")
        self.terminate_fidelity = float(self.config.get("terminate_fidelity", 1.0 - 1e-12))
        self.rng = np.random.default_rng(self.config.get("seed"))

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._observation_size(),),
            dtype=np.float32,
        )
        self.reset()

    @staticmethod
    def _load_gate(gate_name: str | np.ndarray) -> np.ndarray:
        if isinstance(gate_name, str):
            return qops.gate_by_name(gate_name)
        return np.asarray(gate_name, dtype=np.complex128)

    @staticmethod
    def _normalize_noise_observability(value: str) -> str:
        mode = str(value).strip().lower().replace("-", "_")
        aliases = {
            "observed_no_detuning": "observed_without_detuning",
            "rates_only": "observed_without_detuning",
            "observed_rates_only": "observed_without_detuning",
            "std": "observed_detuning_std",
            "std_only": "observed_detuning_std",
            "detuning_std": "observed_detuning_std",
            "observed_std": "observed_detuning_std",
            "observed_std_only": "observed_detuning_std",
            "observed_detuning_std_only": "observed_detuning_std",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"hidden", "observed", "observed_without_detuning", "observed_detuning_std"}:
            raise ValueError(
                "noise_observability must be 'hidden', 'observed', "
                "'observed_without_detuning', or 'observed_detuning_std'"
            )
        return mode

    @staticmethod
    def _target_sampling_mode(target_gate: str | np.ndarray, target_sampling: str | None) -> str | None:
        if target_sampling is not None:
            mode = str(target_sampling).lower()
        elif isinstance(target_gate, str) and target_gate.lower() in {"random_su2", "haar_su2"}:
            mode = "haar_su2"
        else:
            return None
        if mode not in {"haar_su2", "random_su2"}:
            raise ValueError("single-qubit target_sampling must be 'haar_su2' or omitted")
        return "haar_su2"

    def _sample_target(self) -> np.ndarray:
        if self.target_sampling is None:
            return self.fixed_target.copy()
        return qops.haar_su(2, self.rng)

    def _operator_dim(self) -> int:
        return 4 if self.use_superoperator else 2

    def _observation_size(self) -> int:
        matrix_size = self._operator_dim() ** 2
        noise_size = 0
        if self.noise_model.enabled:
            if self.noise_observability == "observed":
                noise_size = 3
            elif self.noise_observability == "observed_without_detuning":
                noise_size = 2
            elif self.noise_observability == "observed_detuning_std":
                noise_size = 3
        return 1 + noise_size + 2 * (2 * matrix_size)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.physical_coefficients = np.zeros((self.num_walsh_modes, 3), dtype=float)
        self.target = self._sample_target()
        self.noise_sample = self.noise_model.sample(self.rng)
        if self.use_superoperator:
            self.current_operator = qops.unitary_to_superoperator(self.initial)
            self.target_operator = qops.unitary_to_superoperator(self.target)
        else:
            self.current_operator = self.initial.copy()
            self.target_operator = self.target.copy()
        self.fidelity = self._compute_fidelity()
        self.prev_fidelity = self.fidelity
        self.reward = 0.0 if self.reward_mode == "old_progress" else self._reward_from_fidelity(self.fidelity)
        return self._get_observation(), self._get_info()

    def _build_hamiltonian_bins(self) -> list[np.ndarray]:
        hamiltonians = []
        active_basis = self.basis[: self.current_step]
        active_coefficients = self.physical_coefficients[: self.current_step]
        for bin_index in range(self.num_time_bins):
            hamiltonian = np.zeros((2, 2), dtype=np.complex128)
            for coeff, basis_row in zip(active_coefficients, active_basis):
                alpha, gamma, phi = coeff
                hamiltonian += basis_row[bin_index] * single_qubit_hamiltonian(alpha, gamma, phi)
            if self.noise_model.enabled:
                hamiltonian += self.noise_sample.detuning[0] * qops.Z
            hamiltonians.append(hamiltonian)
        return hamiltonians

    def _propagate(self):
        hamiltonians = self._build_hamiltonian_bins()
        if self.use_superoperator:
            self.current_operator = qops.propagate_superoperator(
                hamiltonians,
                self.final_time,
                single_qubit_jump_ops(self.noise_sample),
            ) @ qops.unitary_to_superoperator(self.initial)
        else:
            self.current_operator = qops.propagate_unitary(hamiltonians, self.final_time) @ self.initial

    def _compute_fidelity(self) -> float:
        if self.use_superoperator:
            return qops.process_trace_fidelity(self.target_operator, self.current_operator)
        return qops.unitary_fidelity(self.target_operator, self.current_operator)

    def _reward_from_fidelity(self, fidelity: float) -> float:
        return log_infidelity_reward(fidelity, self.reward_eps)

    def _step_reward(self, fidelity: float) -> float:
        if self.reward_mode == "old_progress":
            reward = old_progress_reward(fidelity, self.prev_fidelity, self.reward_eps)
            self.prev_fidelity = fidelity
            return reward
        return self._reward_from_fidelity(fidelity)

    def _residual_operator(self) -> np.ndarray:
        return self.target_operator @ self.current_operator.conj().T

    def _get_observation(self) -> np.ndarray:
        step_fraction = np.array([self.current_step / self.num_walsh_modes], dtype=np.float64)
        parts = [step_fraction]
        if self.noise_model.enabled:
            if self.noise_observability == "observed":
                parts.append(self.noise_model.normalized_vector(self.noise_sample))
            elif self.noise_observability == "observed_without_detuning":
                parts.append(self.noise_model.normalized_rate_vector(self.noise_sample))
            elif self.noise_observability == "observed_detuning_std":
                parts.append(self.noise_model.normalized_std_vector(self.noise_sample))
        parts.append(qops.encode_complex_matrix(self.current_operator))
        parts.append(qops.encode_complex_matrix(self._residual_operator()))
        return np.concatenate(parts).astype(np.float32)

    def _get_info(self) -> dict:
        if self.use_superoperator:
            average_gate_fidelity = qops.average_gate_fidelity_from_process_trace(self.fidelity, 2)
        else:
            average_gate_fidelity = qops.average_gate_fidelity_from_unitary_fidelity(self.fidelity, 2)
        return {
            "fidelity": self.fidelity,
            "average_gate_fidelity": average_gate_fidelity,
            "reward": self.reward,
            "current_step": self.current_step,
            "noise_params": self.noise_sample.as_vector(),
            "physical_coefficients": self.physical_coefficients.copy(),
            "initial_unitary": self.initial.copy(),
            "target_unitary": self.target.copy(),
        }

    def step(self, action):
        if self.current_step >= self.num_walsh_modes:
            raise RuntimeError("episode is already complete; call reset before step")
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.physical_coefficients[self.current_step] = scale_single_action(
            action, self.bounds, self.action_order
        )
        self.current_step += 1
        self._propagate()
        self.fidelity = self._compute_fidelity()
        self.reward = self._step_reward(self.fidelity)
        target_reached = self.fidelity >= self.terminate_fidelity
        horizon_exhausted = self.current_step >= self.num_walsh_modes
        terminated = target_reached or (horizon_exhausted and self.horizon_end == "terminated")
        truncated = horizon_exhausted and not target_reached and self.horizon_end == "truncated"
        return self._get_observation(), self.reward, terminated, truncated, self._get_info()

    def evaluate_physical_coefficients(self, coefficients: np.ndarray) -> dict:
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (self.num_walsh_modes, 3):
            raise ValueError(f"expected coefficients shape {(self.num_walsh_modes, 3)}, got {coefficients.shape}")
        self.physical_coefficients = coefficients.copy()
        self.current_step = self.num_walsh_modes
        self._propagate()
        self.fidelity = self._compute_fidelity()
        self.reward = self._step_reward(self.fidelity)
        return self._get_info()

    def pulse_hamiltonian_bins(self) -> list[np.ndarray]:
        return self._build_hamiltonian_bins()

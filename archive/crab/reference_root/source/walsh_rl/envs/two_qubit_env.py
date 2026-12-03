"""Two-qubit full-Walsh gate-control environment."""

from __future__ import annotations

import numpy as np

from .. import quantum_ops as qops
from .._compat import EnvBase, spaces
from ..controls import (
    TwoQubitControlBounds,
    direct_cartan_action_dim,
    direct_cartan_entangler_hamiltonian,
    kak_exchange_action_dim,
    kak_exchange_detuning_action_dim,
    scale_direct_cartan_action,
    scale_direct_cartan_residual_action,
    scale_kak_exchange_action,
    scale_kak_exchange_detuning_action,
    scale_kak_exchange_detuning_residual_action,
    scale_kak_exchange_residual_action,
    scale_two_qubit_action,
    two_qubit_hamiltonian,
    two_qubit_local_hamiltonian,
)
from ..noise import MarkovianNoiseModel, NoiseSample, two_qubit_jump_ops
from ..rewards import log_infidelity_reward
from ..walsh_basis import walsh_basis


KAK_EXCHANGE_MODELS = {"kak_exchange_27", "kak_exchange_detuning_33", "kak_exchange_33"}
KAK_EXCHANGE_DETUNING_MODELS = {"kak_exchange_detuning_33", "kak_exchange_33"}
LOCAL_PROJECTION_NULL_RTOL = 1.0e-12
TIED_ALPHA_GROUPS = {"alpha_tied", "tied_alpha", "alpha_pair", "alpha_pairs", "tied_alpha_pairs"}
TIED_ALPHA_TQ_DETUNING_GROUPS = {
    "alpha_tied_tq_detuning",
    "tied_alpha_tq_detuning",
    "alpha_tied_with_tq_detuning",
    "tied_alpha_with_tq_detuning",
}
TIED_ALPHA_PLUS_INDICES_GROUPS = {
    "alpha_tied_plus_indices",
    "tied_alpha_plus_indices",
    "alpha_tied_with_indices",
    "tied_alpha_with_indices",
}


class TwoQubitWalshEnv(EnvBase):
    """Two-qubit Walsh-control environment."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = config or {}
        self.control_model = self.config.get("control_model", "legacy_exchange_7")
        if self.control_model not in {"legacy_exchange_7", "direct_cartan_15", *KAK_EXCHANGE_MODELS}:
            raise ValueError(
                "control_model must be 'legacy_exchange_7', 'direct_cartan_15', "
                "'kak_exchange_27', or 'kak_exchange_detuning_33'"
            )
        if self.control_model == "direct_cartan_15":
            self.segment_time = float(self.config.get("segment_time", self.config.get("final_time", 30.0e-9)))
            self.final_time = 3.0 * self.segment_time
        elif self.control_model in KAK_EXCHANGE_MODELS:
            self.segment_time = float(self.config.get("segment_time", self.config.get("final_time", 10.0e-9)))
            self.final_time = 7.0 * self.segment_time
        else:
            self.final_time = float(self.config.get("final_time", 30.0e-9))
            self.segment_time = self.final_time
        self.num_walsh_modes = int(self.config.get("num_walsh_modes", 8))
        self.num_time_bins = int(self.config.get("num_time_bins", self.num_walsh_modes))
        self.walsh_order = self.config.get("walsh_order", "sequency")
        self.basis = walsh_basis(self.num_walsh_modes, self.num_time_bins, self.walsh_order)
        self.bounds = TwoQubitControlBounds.from_config(
            self.config.get("control_bounds", {}), self.segment_time
        )
        if self.control_model == "direct_cartan_15":
            self.coefficient_dim = direct_cartan_action_dim()
        elif self.control_model == "kak_exchange_27":
            self.coefficient_dim = kak_exchange_action_dim()
        elif self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
            self.coefficient_dim = kak_exchange_detuning_action_dim()
        else:
            self.coefficient_dim = 7
        self.action_mode = self._normalize_action_mode(self.config.get("action_mode", "absolute"))
        if self.action_mode in {"residual", "iterative_constant"} and self.control_model not in {
            "direct_cartan_15",
            *KAK_EXCHANGE_MODELS,
        }:
            raise ValueError(
                "residual and iterative_constant action modes are only supported for "
                "control_model='direct_cartan_15', 'kak_exchange_27', "
                "or 'kak_exchange_detuning_33'"
            )
        self.iterative_constant_config = self.config.get("iterative_constant", {})
        self.iterative_basis_mode = self._configured_iterative_basis_mode()
        self.iterative_steps_per_basis = self._configured_iterative_steps_per_basis()
        self.iterative_steps = int(self.iterative_steps_per_basis[0])
        self.iterative_trainable_indices = self._configured_iterative_trainable_indices()
        self.target_config = self.config.get("target_gate", "CZ")
        self.target_sampling = self._target_sampling_mode(self.target_config, self.config.get("target_sampling"))
        self.fixed_target = None if self.target_sampling else self._load_target(self.target_config)
        self.target = self.fixed_target.copy() if self.fixed_target is not None else qops.II.copy()
        self.initial = self._load_target(self.config.get("initial_gate", "II"))
        self.noise_observability = self._normalize_noise_observability(
            self.config.get("noise_observability", "hidden")
        )
        self.observation_mode = self._normalize_observation_mode(
            self.config.get("observation_mode", "dynamic_residual")
        )
        self.paper_include_step_index = bool(self.config.get("paper_include_step_index", False))
        self.noise_model = MarkovianNoiseModel(2, self.config.get("noise", {"enabled": False}))
        self.direct_cartan_detuning_segments = self._configured_direct_cartan_detuning_segments()
        self.kak_exchange_detuning_segments = self._configured_kak_exchange_detuning_segments()
        self.control_error_config = self._configured_control_error()
        self.use_superoperator = self.noise_model.enabled
        self.reward_eps = float(self.config.get("reward_eps", 1e-12))
        self.horizon_end = self.config.get("horizon_end", "terminated")
        if self.horizon_end not in {"terminated", "truncated"}:
            raise ValueError("horizon_end must be 'terminated' or 'truncated'")
        self.terminate_fidelity = float(self.config.get("terminate_fidelity", 1.0 - 1e-12))
        self.rng = np.random.default_rng(self.config.get("seed"))
        self._reference_coefficients_override = None

        self.action_dim = self._iterative_action_dim() if self._is_iterative_constant() else self.coefficient_dim
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._observation_size(),),
            dtype=np.float32,
        )
        self.reset()

    @staticmethod
    def _load_target(gate_name: str | np.ndarray) -> np.ndarray:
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
    def _normalize_observation_mode(value: str) -> str:
        mode = str(value).strip().lower().replace("-", "_")
        aliases = {
            "default": "dynamic_residual",
            "current_residual": "dynamic_residual",
            "paper": "paper_static_unitary_38",
            "paper_38": "paper_static_unitary_38",
            "u_diff": "paper_static_unitary_38",
            "static_unitary": "paper_static_unitary_38",
            "iterative": "iterative_operator_accumulated_action",
            "iterative_operator": "iterative_operator_accumulated_action",
            "operator_accumulated_action": "iterative_operator_accumulated_action",
            "operator_action": "iterative_operator_accumulated_action",
            "iterative_magphase": "iterative_operator_accumulated_action_magphase",
            "iterative_magnitude_phase": "iterative_operator_accumulated_action_magphase",
            "iterative_operator_magphase": "iterative_operator_accumulated_action_magphase",
            "operator_accumulated_action_magphase": "iterative_operator_accumulated_action_magphase",
            "iterative_control": "iterative_control_features",
            "iterative_control_feature": "iterative_control_features",
            "iterative_control_features_only": "iterative_control_features",
            "control_features": "iterative_control_features",
            "slim_iterative": "iterative_control_features",
            "slim": "iterative_control_features",
            "detuning_estimator": "iterative_detuning_estimator_features",
            "detuning_estimator_features": "iterative_detuning_estimator_features",
            "local_z_estimator": "iterative_detuning_estimator_features",
            "local_z_features": "iterative_detuning_estimator_features",
            "z_projection": "iterative_detuning_estimator_features",
            "z_projection_features": "iterative_detuning_estimator_features",
            "full_pauli_projection": "iterative_detuning_estimator_features",
            "pauli_projection": "iterative_detuning_estimator_features",
            "pauli_generator_projection": "iterative_detuning_estimator_features",
            "ptm_projection": "iterative_detuning_estimator_features",
        }
        mode = aliases.get(mode, mode)
        if mode not in {
            "dynamic_residual",
            "paper_static_unitary_38",
            "iterative_operator_accumulated_action",
            "iterative_operator_accumulated_action_magphase",
            "iterative_control_features",
            "iterative_detuning_estimator_features",
        }:
            raise ValueError(
                "observation_mode must be 'dynamic_residual', 'paper_static_unitary_38', "
                "'iterative_operator_accumulated_action', "
                "'iterative_operator_accumulated_action_magphase', or "
                "'iterative_control_features'"
            )
        return mode

    @staticmethod
    def _normalize_action_mode(value: str) -> str:
        mode = str(value).strip().lower().replace("-", "_")
        aliases = {
            "iterative": "iterative_constant",
            "iterative_constant_bias": "iterative_constant",
            "constant_bias_tuning": "iterative_constant",
            "constant_walsh": "iterative_constant",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"absolute", "residual", "iterative_constant"}:
            raise ValueError("action_mode must be 'absolute', 'residual', or 'iterative_constant'")
        return mode

    @staticmethod
    def _target_sampling_mode(target_gate: str | np.ndarray, target_sampling: str | None) -> str | None:
        if target_sampling is not None:
            mode = str(target_sampling).lower()
        elif isinstance(target_gate, str) and target_gate.lower() in {"random_su4", "haar_su4"}:
            mode = "haar_su4"
        else:
            return None
        if mode not in {"haar_su4", "random_su4"}:
            raise ValueError("two-qubit target_sampling must be 'haar_su4' or omitted")
        return "haar_su4"

    def _configured_direct_cartan_detuning_segments(self) -> frozenset[str]:
        noise_config = self.config.get("noise", {})
        value = noise_config.get(
            "direct_cartan_detuning_segments",
            self.config.get("direct_cartan_detuning_segments", ("right", "entangler", "left")),
        )
        if isinstance(value, str):
            aliases = {
                "all": ("right", "entangler", "left"),
                "none": (),
                "local": ("right", "left"),
                "local_only": ("right", "left"),
                "no_entangler": ("right", "left"),
            }
            normalized = value.strip().lower().replace("-", "_")
            segments = aliases.get(normalized, (normalized,))
        else:
            segments = tuple(value)
        valid = {"right", "entangler", "left"}
        result = frozenset(str(segment).strip().lower().replace("-", "_") for segment in segments)
        if not result.issubset(valid):
            invalid = ", ".join(sorted(result - valid))
            raise ValueError(
                "direct_cartan_detuning_segments can only contain 'right', 'entangler', "
                f"and 'left'; got invalid segment(s): {invalid}"
            )
        return result

    def _configured_kak_exchange_detuning_segments(self) -> frozenset[str]:
        noise_config = self.config.get("noise", {})
        value = noise_config.get(
            "kak_exchange_detuning_segments",
            self.config.get("kak_exchange_detuning_segments", ("sq1", "sq2", "sq3", "sq4")),
        )
        if isinstance(value, str):
            normalized = value.strip().lower().replace("-", "_")
            aliases = {
                "all": ("sq1", "tq1", "sq2", "tq2", "sq3", "tq3", "sq4"),
                "none": (),
                "local": ("sq1", "sq2", "sq3", "sq4"),
                "local_only": ("sq1", "sq2", "sq3", "sq4"),
                "single_qubit": ("sq1", "sq2", "sq3", "sq4"),
                "sq": ("sq1", "sq2", "sq3", "sq4"),
                "no_entangler": ("sq1", "sq2", "sq3", "sq4"),
                "entangler": ("tq1", "tq2", "tq3"),
                "two_qubit": ("tq1", "tq2", "tq3"),
                "tq": ("tq1", "tq2", "tq3"),
            }
            segments = aliases.get(normalized, (normalized,))
        else:
            segments = tuple(value)
        valid = {"sq1", "tq1", "sq2", "tq2", "sq3", "tq3", "sq4"}
        result = frozenset(str(segment).strip().lower().replace("-", "_") for segment in segments)
        if not result.issubset(valid):
            invalid = ", ".join(sorted(result - valid))
            raise ValueError(
                "kak_exchange_detuning_segments can only contain 'sq1', 'tq1', "
                f"'sq2', 'tq2', 'sq3', 'tq3', and 'sq4'; got invalid segment(s): {invalid}"
            )
        return result

    def _configured_control_error(self) -> dict:
        config = dict(self.config.get("control_error", {}))
        if not config:
            config = dict(self.config.get("control_noise", {}))
        if not config:
            config = dict(self.config.get("noise", {}).get("control_error", {}))

        enabled = bool(config.get("enabled", False))
        model = str(config.get("model", config.get("type", "relative_action"))).strip().lower().replace("-", "_")
        model_aliases = {
            "relative": "relative_action",
            "multiplicative": "relative_action",
            "relative_coefficient": "relative_action",
            "relative_control": "relative_action",
            "absolute": "absolute_coefficient",
            "additive": "absolute_coefficient",
        }
        model = model_aliases.get(model, model)
        if model not in {"relative_action", "absolute_coefficient"}:
            raise ValueError("control_error.model must be 'relative_action' or 'absolute_coefficient'")

        mode = str(config.get("mode", "systematic")).strip().lower().replace("-", "_")
        aliases = {
            "episode": "systematic",
            "episode_static": "systematic",
            "fixed": "systematic",
            "static": "systematic",
            "per_episode": "systematic",
            "per_step": "random",
            "resampled": "random",
            "iid": "random",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"systematic", "random"}:
            raise ValueError("control_error.mode must be 'systematic' or 'random'")

        fraction = float(config.get("fraction", config.get("std_fraction", 0.0)))
        if fraction < 0.0:
            raise ValueError("control_error fraction must be non-negative")

        std = 0.0
        if model == "absolute_coefficient":
            if "std" in config:
                std = float(config["std"])
            else:
                fraction_for_std = float(config.get("fraction", config.get("std_fraction", 0.0)))
                scale = float(config.get("scale", config.get("action_scale", 1.0)))
                std = fraction_for_std * scale
            if std < 0.0:
                raise ValueError("control_error std must be non-negative")
            enabled = enabled and std > 0.0
        else:
            enabled = enabled and fraction > 0.0

        iterative_application = str(
            config.get(
                "iterative_application",
                config.get("iterative_constant_application", "incremental"),
            )
        )
        iterative_application = iterative_application.strip().lower().replace("-", "_")
        iterative_aliases = {
            "per_step": "incremental",
            "step": "incremental",
            "accumulated": "incremental",
            "final": "final_command",
            "final_residual": "final_command",
            "single_final": "final_command",
            "whole_command": "final_command",
            "resample_command": "final_command",
        }
        iterative_application = iterative_aliases.get(iterative_application, iterative_application)
        if iterative_application not in {"incremental", "final_command"}:
            raise ValueError(
                "control_error.iterative_application must be 'incremental' or 'final_command'"
            )

        return {
            "enabled": enabled,
            "mode": mode,
            "model": model,
            "fraction": fraction,
            "std": std,
            "iterative_application": iterative_application,
        }

    def _sample_target(self) -> np.ndarray:
        if self.target_sampling is None:
            return self.fixed_target.copy()
        return qops.haar_su(4, self.rng)

    def _operator_dim(self) -> int:
        return 16 if self.use_superoperator else 4

    def _is_iterative_constant(self) -> bool:
        return self.action_mode == "iterative_constant"

    def _configured_iterative_basis_mode(self) -> str:
        if not self._is_iterative_constant():
            return "single"
        mode = str(
            self.iterative_constant_config.get(
                "basis_update_mode",
                self.iterative_constant_config.get("basis_mode", "single"),
            )
        )
        mode = mode.strip().lower().replace("-", "_")
        aliases = {
            "one": "single",
            "constant": "single",
            "mode0": "single",
            "first": "single",
            "sequential_basis": "sequential",
            "basis_sequential": "sequential",
            "per_basis": "sequential",
            "scan": "sequential",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"single", "sequential"}:
            raise ValueError("iterative_constant.basis_update_mode must be 'single' or 'sequential'")
        if mode == "sequential" and self.num_walsh_modes < 1:
            raise ValueError("sequential iterative_constant mode requires at least one Walsh mode")
        return mode

    def _is_iterative_sequential_basis(self) -> bool:
        return self._is_iterative_constant() and self.iterative_basis_mode == "sequential"

    def _configured_iterative_steps(self) -> int:
        return int(self._configured_iterative_steps_per_basis()[0])

    def _configured_iterative_steps_per_basis(self) -> np.ndarray:
        if not self._is_iterative_constant():
            return np.full(self.num_walsh_modes, self.num_walsh_modes, dtype=int)
        steps = self.iterative_constant_config.get(
            "steps_per_basis",
            self.iterative_constant_config.get(
                "basis_steps",
                self.iterative_constant_config.get("steps",
            self.config.get("iteration_steps", self.config.get("iterative_steps", self.num_walsh_modes)),
                ),
            ),
        )
        values = np.asarray(steps, dtype=int)
        if values.ndim == 0:
            value = int(values)
            if value <= 0:
                raise ValueError("iterative_constant steps must be positive")
            return np.full(self.num_walsh_modes, value, dtype=int)
        values = values.reshape(-1)
        if values.size != self.num_walsh_modes:
            raise ValueError(
                "iterative_constant.steps_per_basis must be a scalar or have length num_walsh_modes "
                f"({self.num_walsh_modes})"
            )
        if np.any(values <= 0):
            raise ValueError("iterative_constant steps must be positive")
        return values.astype(int)

    def _configured_iterative_trainable_indices(self) -> np.ndarray:
        if not self._is_iterative_constant():
            return np.arange(self.coefficient_dim, dtype=int)
        value = self.iterative_constant_config.get("trainable_indices")
        if value is None:
            group = str(self.iterative_constant_config.get("trainable_group", "all")).strip().lower()
            if group == "all":
                return np.arange(self.coefficient_dim, dtype=int)
            if group == "alpha":
                return self._alpha_indices()
            if group in TIED_ALPHA_GROUPS:
                return self._alpha_indices()
            if group in TIED_ALPHA_TQ_DETUNING_GROUPS:
                tq_indices = self._tq_detuning_indices()
                if tq_indices.size == 0:
                    raise ValueError(
                        "iterative_constant.trainable_group with tq_detuning requires "
                        "control_model='kak_exchange_detuning_33'"
                )
                return np.concatenate([self._alpha_indices(), tq_indices])
            if group in TIED_ALPHA_PLUS_INDICES_GROUPS:
                return np.concatenate([self._alpha_indices(), self._additional_trainable_indices()])
            raise ValueError(
                "iterative_constant.trainable_group must be 'all', 'alpha', 'alpha_tied', "
                "'alpha_tied_tq_detuning', or 'alpha_tied_plus_indices'"
            )
        indices = np.array([int(index) for index in value], dtype=int)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("iterative_constant.trainable_indices must be a non-empty 1D sequence")
        if np.any(indices < 0) or np.any(indices >= self.coefficient_dim):
            raise ValueError("iterative_constant.trainable_indices contains an out-of-range index")
        if np.unique(indices).size != indices.size:
            raise ValueError("iterative_constant.trainable_indices must not contain duplicates")
        return indices

    def _uses_tied_alpha_action(self) -> bool:
        if not self._is_iterative_constant():
            return False
        group = str(self.iterative_constant_config.get("trainable_group", "")).strip().lower()
        if (
            group in TIED_ALPHA_GROUPS
            or group in TIED_ALPHA_TQ_DETUNING_GROUPS
            or group in TIED_ALPHA_PLUS_INDICES_GROUPS
        ):
            return True
        return bool(self.iterative_constant_config.get("tie_alpha_pairs", False))

    def _uses_tied_alpha_tq_detuning_action(self) -> bool:
        if not self._is_iterative_constant():
            return False
        group = str(self.iterative_constant_config.get("trainable_group", "")).strip().lower()
        return group in TIED_ALPHA_TQ_DETUNING_GROUPS

    def _uses_tied_alpha_plus_indices_action(self) -> bool:
        if not self._is_iterative_constant():
            return False
        group = str(self.iterative_constant_config.get("trainable_group", "")).strip().lower()
        return group in TIED_ALPHA_PLUS_INDICES_GROUPS

    def _iterative_action_dim(self) -> int:
        if self._uses_tied_alpha_plus_indices_action():
            return 2 + self._additional_trainable_indices().size
        return 2 if self._uses_tied_alpha_action() else len(self.iterative_trainable_indices)

    def _expand_iterative_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float)
        if not self._uses_tied_alpha_action():
            return action
        expected_shape = (self._iterative_action_dim(),)
        if action.shape != expected_shape:
            raise ValueError(f"tied alpha action must have shape {expected_shape}, got {action.shape}")
        alpha_indices = self._alpha_indices()
        expanded = np.zeros(self.iterative_trainable_indices.size, dtype=float)
        qubit_1_positions, qubit_2_positions = self._alpha_tie_groups()
        expanded[qubit_1_positions] = action[0]
        expanded[qubit_2_positions] = action[1]
        if self._uses_tied_alpha_tq_detuning_action():
            tq_offset = alpha_indices.size
            tq_count = self._tq_detuning_indices().size
            expanded[tq_offset : tq_offset + tq_count : 2] = action[0]
            expanded[tq_offset + 1 : tq_offset + tq_count : 2] = action[1]
        if self._uses_tied_alpha_plus_indices_action():
            extra_start = alpha_indices.size
            extra_count = self._additional_trainable_indices().size
            expanded[extra_start : extra_start + extra_count] = action[2:]
        return expanded

    def _episode_horizon(self) -> int:
        if self._is_iterative_sequential_basis():
            return int(np.sum(self.iterative_steps_per_basis))
        return self.iterative_steps if self._is_iterative_constant() else self.num_walsh_modes

    def _current_iterative_basis_index(self) -> int:
        if not self._is_iterative_sequential_basis():
            return 0
        boundaries = np.cumsum(self.iterative_steps_per_basis)
        index = int(np.searchsorted(boundaries, self.current_step, side="right"))
        return min(index, self.num_walsh_modes - 1)

    def _current_iterative_basis_step(self) -> int:
        if not self._is_iterative_sequential_basis():
            return self.current_step
        if self.current_step >= self._episode_horizon():
            return int(self.iterative_steps_per_basis[-1])
        basis_index = self._current_iterative_basis_index()
        previous_steps = int(np.sum(self.iterative_steps_per_basis[:basis_index]))
        return int(self.current_step - previous_steps)

    def _current_iterative_basis_total_steps(self) -> int:
        if not self._is_iterative_sequential_basis():
            return self.iterative_steps
        return int(self.iterative_steps_per_basis[self._current_iterative_basis_index()])

    def _observed_accumulated_action_dim(self) -> int:
        if not self._is_iterative_constant():
            return self.coefficient_dim
        if not self._is_iterative_sequential_basis():
            if bool(self.iterative_constant_config.get("observe_full_accumulated_action", False)):
                return self.coefficient_dim
            return len(self.iterative_trainable_indices)
        if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
            basis_count = self.num_walsh_modes
        else:
            basis_count = 1
        if bool(self.iterative_constant_config.get("observe_full_accumulated_action", False)):
            return basis_count * self.coefficient_dim
        return basis_count * len(self.iterative_trainable_indices)

    def _observed_accumulated_action(self) -> np.ndarray:
        if not self._is_iterative_constant():
            return self.accumulated_action.astype(np.float64)

        observe_physical = bool(
            self.iterative_constant_config.get("observe_physical_accumulated_action", False)
        )
        observation_scale = self.iterative_constant_config.get("accumulated_action_observation_scale")

        if not self._is_iterative_sequential_basis():
            if bool(self.iterative_constant_config.get("observe_full_accumulated_action", False)):
                actions = self.accumulated_action
                scales = self.iterative_action_scales
            else:
                actions = self.accumulated_action[self.iterative_trainable_indices]
                scales = self.iterative_action_scales[self.iterative_trainable_indices]
            return self._format_observed_accumulated_action(actions, scales, observe_physical, observation_scale)

        if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
            actions = self.accumulated_action
            scales = self.iterative_action_scales
            if not bool(self.iterative_constant_config.get("observe_full_accumulated_action", False)):
                actions = actions[:, self.iterative_trainable_indices]
                scales = scales[:, self.iterative_trainable_indices]
            return self._format_observed_accumulated_action(actions, scales, observe_physical, observation_scale)

        basis_index = self._current_iterative_basis_index()
        if bool(self.iterative_constant_config.get("observe_full_accumulated_action", False)):
            actions = self.accumulated_action[basis_index]
            scales = self.iterative_action_scales[basis_index]
        else:
            actions = self.accumulated_action[basis_index, self.iterative_trainable_indices]
            scales = self.iterative_action_scales[basis_index, self.iterative_trainable_indices]
        return self._format_observed_accumulated_action(actions, scales, observe_physical, observation_scale)

    def _tied_alpha_physical_accumulated_action_dim(self) -> int:
        if not self._include_alpha_accumulated_action_observation():
            return 0
        if self._observe_untied_alpha_accumulated_action():
            multiplier = self.num_walsh_modes if bool(
                self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
            ) else 1
            return multiplier * self._alpha_indices().size
        if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
            return 2 * self.num_walsh_modes
        return 2

    def _tied_alpha_physical_accumulated_action(self) -> np.ndarray:
        if not self._include_alpha_accumulated_action_observation():
            return np.array([], dtype=np.float64)
        alpha_indices = self._alpha_indices()
        if self._is_iterative_sequential_basis():
            if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
                actions = self.accumulated_action[:, alpha_indices]
                scales = self.iterative_action_scales[:, alpha_indices]
            else:
                basis_index = self._current_iterative_basis_index()
                actions = self.accumulated_action[basis_index : basis_index + 1, alpha_indices]
                scales = self.iterative_action_scales[basis_index : basis_index + 1, alpha_indices]
        else:
            actions = self.accumulated_action[alpha_indices][None, :]
            scales = self.iterative_action_scales[alpha_indices][None, :]
        physical = actions * scales
        if self._observe_untied_alpha_accumulated_action():
            observed = physical
            observation_scale = self.iterative_constant_config.get("accumulated_action_observation_scale")
            if observation_scale is not None:
                scale = float(observation_scale)
                if scale <= 0.0:
                    raise ValueError("iterative_constant.accumulated_action_observation_scale must be positive")
                observed = observed / scale
            return observed.reshape(-1).astype(np.float64)
        qubit_1_positions, qubit_2_positions = self._alpha_tie_groups()
        tied = np.column_stack(
            [
                np.mean(physical[:, qubit_1_positions], axis=1),
                np.mean(physical[:, qubit_2_positions], axis=1),
            ]
        )
        observation_scale = self.iterative_constant_config.get("accumulated_action_observation_scale")
        if observation_scale is not None:
            scale = float(observation_scale)
            if scale <= 0.0:
                raise ValueError("iterative_constant.accumulated_action_observation_scale must be positive")
            tied = tied / scale
        return tied.reshape(-1).astype(np.float64)

    def _include_tq_detuning_action_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get("include_tq_detuning_action_observation", False)
        ) and self._tq_detuning_indices().size > 0

    def _tq_detuning_physical_accumulated_action_dim(self) -> int:
        if not self._include_tq_detuning_action_observation():
            return 0
        if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
            return self.num_walsh_modes * self._tq_detuning_indices().size
        return self._tq_detuning_indices().size

    def _tq_detuning_action_observation_scale(self) -> float:
        scale = self.iterative_constant_config.get("tq_detuning_action_observation_scale")
        if scale is None:
            scale = self.iterative_constant_config.get(
                "tq_detuning_alpha_scale",
                self.config.get("noise", {}).get("detuning_std", self._default_iterative_scale()),
            )
        scale = float(scale)
        if scale <= 0.0:
            raise ValueError("iterative_constant.tq_detuning_action_observation_scale must be positive")
        return scale

    def _tq_detuning_physical_accumulated_action(self) -> np.ndarray:
        if not self._include_tq_detuning_action_observation():
            return np.array([], dtype=np.float64)
        tq_indices = self._tq_detuning_indices()
        if self._is_iterative_sequential_basis():
            if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
                actions = self.accumulated_action[:, tq_indices]
                scales = self.iterative_action_scales[:, tq_indices]
            else:
                basis_index = self._current_iterative_basis_index()
                actions = self.accumulated_action[basis_index : basis_index + 1, tq_indices]
                scales = self.iterative_action_scales[basis_index : basis_index + 1, tq_indices]
        else:
            actions = self.accumulated_action[tq_indices][None, :]
            scales = self.iterative_action_scales[tq_indices][None, :]
        physical = actions * scales
        return (physical / self._tq_detuning_action_observation_scale()).reshape(-1).astype(np.float64)

    def _observe_untied_alpha_accumulated_action(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "observe_untied_alpha_accumulated_action",
                self.iterative_constant_config.get("observe_free_alpha_accumulated_action", False),
            )
        )

    def _include_alpha_accumulated_action_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_alpha_accumulated_action_observation",
                True,
            )
        )

    @staticmethod
    def _format_observed_accumulated_action(
        actions: np.ndarray,
        scales: np.ndarray,
        observe_physical: bool,
        observation_scale,
    ) -> np.ndarray:
        values = np.asarray(actions, dtype=np.float64)
        if observe_physical:
            values = values * np.asarray(scales, dtype=np.float64)
        if observation_scale is not None:
            scale = float(observation_scale)
            if scale <= 0.0:
                raise ValueError("iterative_constant.accumulated_action_observation_scale must be positive")
            values = values / scale
        return values.reshape(-1).astype(np.float64)

    def _iterative_extra_observation_dim(self) -> int:
        if not self._is_iterative_constant():
            return 0
        extra = int(bool(self.iterative_constant_config.get("include_step_index", False)))
        extra += int(bool(self.iterative_constant_config.get("include_basis_index", False)))
        extra += int(bool(self.iterative_constant_config.get("include_basis_step_index", False)))
        if bool(self.iterative_constant_config.get("include_noise_observation", False)):
            extra += 3 * self.noise_model.n_qubits
        if bool(self.iterative_constant_config.get("include_detuning_observation", False)):
            extra += self.noise_model.n_qubits
        if bool(self.iterative_constant_config.get("include_kak_alpha_observation", False)):
            extra += self._alpha_indices().size
        return extra

    def _detuning_estimator_history_length(self) -> int:
        return max(0, int(self.iterative_constant_config.get("detuning_estimator_history_length", 0)))

    def _include_fidelity_observation(self) -> bool:
        return bool(self.iterative_constant_config.get("include_fidelity_observation", True))

    def _detuning_estimator_base_feature_dim(self) -> int:
        return (
            self._iterative_extra_observation_dim()
            + self._residual_projection_dim()
            + int(self._include_fidelity_observation())
            + self._tied_alpha_physical_accumulated_action_dim()
            + self._tq_detuning_physical_accumulated_action_dim()
            + self._extra_trainable_accumulated_action_dim()
            + self._full_kak_observation_dim()
            + self._toggling_z_projection_observation_dim()
            + self._local_action_toggling_projection_observation_dim()
            + self._fixed_kak_action_toggling_projection_observation_dim()
            + self._basis_alpha_detuning_observation_dim()
            + self._basis_alpha_residual_observation_dim()
            + self._basis_action_tangent_projection_observation_dim()
            + self._basis_action_tangent_authority_observation_dim()
            + self._toggling_belief_observation_dim()
            + self._sensitivity_detuning_observation_dim()
            + self._detuning_belief_observation_dim()
        )

    def _detuning_estimator_observation_dim(self) -> int:
        return self._detuning_estimator_base_feature_dim() * (
            1 + self._detuning_estimator_history_length()
        )

    def _uses_detuning_estimator_observation(self) -> bool:
        return self.observation_mode == "iterative_detuning_estimator_features"

    def _residual_projection_mode(self) -> str:
        mode = str(
            self.iterative_constant_config.get(
                "residual_projection",
                self.iterative_constant_config.get("detuning_projection", "local_z"),
            )
        )
        mode = mode.strip().lower().replace("-", "_")
        aliases = {
            "off": "none",
            "disabled": "none",
            "no_projection": "none",
            "z": "local_z",
            "local_z_projection": "local_z",
            "z_projection": "local_z",
            "local": "local_pauli",
            "single_qubit_pauli": "local_pauli",
            "single_qubit_pauli_projection": "local_pauli",
            "local_pauli_projection": "local_pauli",
            "pauli": "full_pauli",
            "full_pauli_projection": "full_pauli",
            "pauli_generator": "full_pauli",
            "pauli_generator_projection": "full_pauli",
            "ptm": "full_pauli",
            "ptm_projection": "full_pauli",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"none", "local_z", "local_pauli", "full_pauli"}:
            raise ValueError(
                "iterative_constant.residual_projection must be "
                "'none', 'local_z', 'local_pauli', or 'full_pauli'"
            )
        return mode

    def _residual_projection_dim(self) -> int:
        return {"none": 0, "local_z": 2, "local_pauli": 6, "full_pauli": 15}[
            self._residual_projection_mode()
        ]

    def _detuning_feature_clipping_enabled(self, feature: str) -> bool:
        return bool(
            self.iterative_constant_config.get(
                f"clip_{feature}_observation",
                self.iterative_constant_config.get("clip_detuning_estimator_observations", True),
            )
        )

    def _maybe_clip_detuning_feature(self, values: np.ndarray, feature: str) -> np.ndarray:
        normalized = np.asarray(values, dtype=np.float64)
        if self._detuning_feature_clipping_enabled(feature):
            normalized = np.clip(normalized, -1.0, 1.0)
        return normalized.astype(np.float64)

    def _residual_generator(self, operator: np.ndarray | None = None) -> np.ndarray:
        if operator is None and getattr(self, "_residual_generator_cache", None) is not None:
            return self._residual_generator_cache.copy()
        residual = self._residual_operator() if operator is None else self.target_operator @ operator.conj().T
        if self.use_superoperator:
            generator = qops.la.logm(residual) / max(self.final_time, np.finfo(float).eps)
        else:
            residual_unitary = np.asarray(residual, dtype=np.complex128)
            generator = 1j * qops.la.logm(residual_unitary) / max(self.final_time, np.finfo(float).eps)
            generator = 0.5 * (generator + generator.conj().T)
        if operator is None:
            self._residual_generator_cache = generator.copy()
        return generator

    def _projection_values_for_operators(
        self,
        operators: list[np.ndarray] | tuple[np.ndarray, ...],
        operator: np.ndarray | None = None,
    ) -> np.ndarray:
        generator = self._residual_generator(operator)
        if self.use_superoperator:
            basis_generators = [qops.liouvillian(basis_operator, []) for basis_operator in operators]
        else:
            basis_generators = list(operators)

        projections = []
        for basis_generator in basis_generators:
            denominator = np.vdot(basis_generator, basis_generator)
            if abs(denominator) <= 0.0:
                projections.append(0.0)
            else:
                projections.append(float(np.real(np.vdot(basis_generator, generator) / denominator)))
        return np.array(projections, dtype=np.float64)

    @staticmethod
    def _pauli_projection_basis() -> list[tuple[str, np.ndarray]]:
        return [
            ("XI", qops.X1),
            ("YI", qops.Y1),
            ("ZI", qops.Z1),
            ("IX", qops.X2),
            ("IY", qops.Y2),
            ("IZ", qops.Z2),
            ("XX", qops.XX),
            ("XY", np.kron(qops.X, qops.Y)),
            ("XZ", np.kron(qops.X, qops.Z)),
            ("YX", np.kron(qops.Y, qops.X)),
            ("YY", qops.YY),
            ("YZ", np.kron(qops.Y, qops.Z)),
            ("ZX", np.kron(qops.Z, qops.X)),
            ("ZY", np.kron(qops.Z, qops.Y)),
            ("ZZ", qops.ZZ),
        ]

    def _residual_projection_values(
        self,
        operator: np.ndarray | None = None,
        projection_mode: str | None = None,
    ) -> np.ndarray:
        projection_mode = self._residual_projection_mode() if projection_mode is None else projection_mode
        if projection_mode == "none":
            return np.array([], dtype=np.float64)
        if projection_mode == "local_z":
            operators = [qops.Z1, qops.Z2]
        elif projection_mode == "local_pauli":
            operators = [pauli for _, pauli in self._pauli_projection_basis()[:6]]
        else:
            operators = [pauli for _, pauli in self._pauli_projection_basis()]
        return self._projection_values_for_operators(operators, operator=operator)

    def _residual_projection_observation(self) -> np.ndarray:
        values = self._residual_projection_values()
        if values.size == 0:
            return values
        scale = self.iterative_constant_config.get("z_projection_observation_scale")
        if scale is None:
            scale = self.config.get("noise", {}).get(
                "detuning_observation_scale",
                self.config.get("noise", {}).get("detuning_std", 1.0),
            )
        scale = float(scale)
        if scale <= 0.0:
            raise ValueError("iterative_constant.z_projection_observation_scale must be positive")
        return self._maybe_clip_detuning_feature(values / scale, "residual_projection")

    def _local_z_projection_observation(self) -> np.ndarray:
        return self._residual_projection_observation()

    def _include_toggling_z_projection_observation(self) -> bool:
        return bool(self.iterative_constant_config.get("include_toggling_z_projection_observation", False))

    def _include_fixed_kak_action_toggling_projection_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_fixed_kak_action_toggling_projection_observation",
                False,
            )
        )

    def _fixed_kak_action_toggling_indices(self) -> np.ndarray:
        configured_pairs = self.iterative_constant_config.get(
            "fixed_kak_action_toggling_pairs"
        )
        if configured_pairs is not None:
            pairs = np.asarray(configured_pairs, dtype=int)
            if pairs.size == 0:
                return np.array([], dtype=int)
            if pairs.ndim != 2 or pairs.shape[1] != 2:
                raise ValueError(
                    "fixed_kak_action_toggling_pairs must contain [basis, coefficient] pairs"
                )
            indices = pairs[:, 1]
            if np.any((indices < 0) | (indices >= self.coefficient_dim)):
                raise ValueError(
                    "fixed_kak_action_toggling_pairs contains an out-of-range coefficient"
                )
            return indices
        raw = self.iterative_constant_config.get("fixed_kak_action_toggling_indices", [])
        indices = np.asarray(raw, dtype=int)
        if indices.ndim != 1:
            raise ValueError("fixed_kak_action_toggling_indices must be a 1D sequence")
        if np.any((indices < 0) | (indices >= self.coefficient_dim)):
            raise ValueError("fixed_kak_action_toggling_indices contains an out-of-range index")
        if np.unique(indices).size != indices.size:
            raise ValueError("fixed_kak_action_toggling_indices must not contain duplicates")
        return indices

    def _fixed_kak_action_toggling_basis_indices(self) -> np.ndarray:
        configured_pairs = self.iterative_constant_config.get(
            "fixed_kak_action_toggling_pairs"
        )
        if configured_pairs is None:
            return np.full(
                self._fixed_kak_action_toggling_indices().size,
                self._fixed_kak_action_toggling_basis_index(),
                dtype=int,
            )
        pairs = np.asarray(configured_pairs, dtype=int)
        if pairs.size == 0:
            return np.array([], dtype=int)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(
                "fixed_kak_action_toggling_pairs must contain [basis, coefficient] pairs"
            )
        bases = pairs[:, 0]
        if np.any((bases < 0) | (bases >= self.num_walsh_modes)):
            raise ValueError(
                "fixed_kak_action_toggling_pairs contains an out-of-range Walsh basis"
            )
        if np.unique(pairs, axis=0).shape[0] != pairs.shape[0]:
            raise ValueError("fixed_kak_action_toggling_pairs must not contain duplicates")
        return bases

    def _fixed_kak_action_toggling_basis_index(self) -> int:
        basis_index = int(
            self.iterative_constant_config.get(
                "fixed_kak_action_toggling_basis_index",
                self._current_iterative_basis_index(),
            )
        )
        if basis_index < 0 or basis_index >= self.num_walsh_modes:
            raise ValueError("fixed_kak_action_toggling_basis_index is outside the Walsh basis")
        return basis_index

    def _fixed_kak_action_toggling_projection_observation_dim(self) -> int:
        if not self._include_fixed_kak_action_toggling_projection_observation():
            return 0
        return int(self._fixed_kak_action_toggling_indices().size)

    def _fixed_kak_action_toggling_projection_scales(self) -> np.ndarray:
        indices = self._fixed_kak_action_toggling_indices()
        configured = self.iterative_constant_config.get(
            "fixed_kak_action_toggling_projection_scale",
            self.config.get("noise", {}).get(
                "detuning_observation_scale",
                self.config.get("noise", {}).get("detuning_std", 1.0),
            ),
        )
        scales = np.asarray(configured, dtype=float)
        if scales.ndim == 0:
            scales = np.full(indices.size, float(scales), dtype=float)
        else:
            scales = scales.reshape(-1)
            if scales.size != indices.size:
                raise ValueError(
                    "fixed_kak_action_toggling_projection_scale must be a scalar or match "
                    "fixed_kak_action_toggling_indices"
                )
        if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("fixed KAK action toggling projection scales must be finite and positive")
        return scales

    def _include_toggling_belief_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_toggling_belief_observation",
                self.iterative_constant_config.get("include_toggling_detuning_belief_observation", False),
            )
        )

    def _include_basis_alpha_detuning_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_basis_alpha_detuning_observation",
                False,
            )
        )

    def _include_basis_alpha_residual_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_basis_alpha_residual_observation",
                False,
            )
        )

    def _basis_alpha_detuning_observation_dim(self) -> int:
        return int(self._alpha_indices().size) if self._include_basis_alpha_detuning_observation() else 0

    def _basis_alpha_residual_observation_dim(self) -> int:
        return int(self._alpha_indices().size) if self._include_basis_alpha_residual_observation() else 0

    def _include_basis_action_tangent_projection_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_basis_action_tangent_projection_observation",
                self.iterative_constant_config.get("include_basis_action_tangent_observation", False),
            )
        )

    def _include_basis_action_tangent_authority_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_basis_action_tangent_authority_observation",
                self.iterative_constant_config.get("include_basis_action_tangent_norm_observation", False),
            )
        )

    def _basis_action_tangent_indices(self) -> np.ndarray:
        value = self.iterative_constant_config.get(
            "basis_action_tangent_indices",
            self._additional_trainable_indices(),
        )
        indices = np.asarray(value, dtype=int).reshape(-1)
        if indices.size == 0:
            raise ValueError(
                "basis-action-tangent observations require basis_action_tangent_indices "
                "or additional_trainable_indices"
            )
        if np.any(indices < 0) or np.any(indices >= self.coefficient_dim):
            raise ValueError("iterative_constant.basis_action_tangent_indices contains an out-of-range index")
        if np.unique(indices).size != indices.size:
            raise ValueError("iterative_constant.basis_action_tangent_indices must not contain duplicates")
        for index in indices:
            self._kak_exchange_control_role(int(index))
        return indices.astype(int)

    def _basis_action_tangent_projection_observation_dim(self) -> int:
        if not self._include_basis_action_tangent_projection_observation():
            return 0
        return int(self._basis_action_tangent_indices().size)

    def _basis_action_tangent_authority_observation_dim(self) -> int:
        if not self._include_basis_action_tangent_authority_observation():
            return 0
        return int(self._basis_action_tangent_indices().size)

    def _basis_alpha_observation_scale(self, feature: str) -> float:
        feature_key = f"basis_alpha_{feature}_observation_scale"
        scale = float(
            self.iterative_constant_config.get(
                feature_key,
                self.iterative_constant_config.get(
                    "basis_alpha_observation_scale",
                    self.config.get("noise", {}).get(
                        "detuning_observation_scale",
                        self.config.get("noise", {}).get("detuning_std", 1.0),
                    ),
                ),
            )
        )
        if scale <= 0.0:
            raise ValueError(f"iterative_constant.{feature_key} must be positive")
        return scale

    def _deterministic_alpha_controller_mode(self) -> str:
        mode = str(
            self.iterative_constant_config.get(
                "deterministic_alpha_controller",
                self.iterative_constant_config.get("base_alpha_controller", "none"),
            )
        )
        mode = mode.strip().lower().replace("-", "_")
        aliases = {
            "false": "none",
            "off": "none",
            "disabled": "none",
            "cheap_toggling": "toggling_belief",
            "cheap_toggling_belief": "toggling_belief",
            "toggling_detuning_belief": "toggling_belief",
            "observed_detuning": "observed",
            "true_detuning": "observed",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"none", "toggling_belief", "observed"}:
            raise ValueError(
                "iterative_constant.deterministic_alpha_controller must be "
                "'none', 'toggling_belief', or 'observed'"
            )
        return mode

    def _uses_deterministic_alpha_controller(self) -> bool:
        return self._is_iterative_constant() and self._deterministic_alpha_controller_mode() != "none"

    def _deterministic_alpha_controller_update_mode(self) -> str:
        mode = str(self.iterative_constant_config.get("deterministic_alpha_controller_update", "reset"))
        mode = mode.strip().lower().replace("-", "_")
        aliases = {
            "once": "reset",
            "episode": "reset",
            "per_episode": "reset",
            "initial": "reset",
            "per_step": "step",
            "every_step": "step",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"reset", "step"}:
            raise ValueError("iterative_constant.deterministic_alpha_controller_update must be 'reset' or 'step'")
        return mode

    def _deterministic_alpha_controller_clip(self) -> float:
        default = self.iterative_constant_config.get("deterministic_alpha_controller_clip")
        if default is None:
            return np.inf
        clip = float(default)
        if clip <= 0.0:
            raise ValueError("iterative_constant.deterministic_alpha_controller_clip must be positive")
        return clip

    def _apply_deterministic_alpha_controller(self) -> None:
        mode = self._deterministic_alpha_controller_mode()
        if mode == "none":
            return
        if not self._is_iterative_constant():
            raise ValueError("deterministic_alpha_controller is only supported for iterative_constant action mode")
        alpha_indices = self._alpha_indices()
        if alpha_indices.size == 0:
            return

        if mode == "observed":
            estimate = self.noise_sample.detuning.astype(np.float64)
        else:
            estimate, _, _ = self._toggling_detuning_belief_fit()

        gain = float(self.iterative_constant_config.get("deterministic_alpha_controller_gain", 1.0))
        physical_pair = -gain * np.asarray(estimate, dtype=np.float64)
        clip = self._deterministic_alpha_controller_clip()
        if np.isfinite(clip):
            physical_pair = np.clip(physical_pair, -clip, clip)

        qubit_1_positions, qubit_2_positions = self._alpha_tie_groups()
        physical_alpha = np.zeros(alpha_indices.size, dtype=np.float64)
        physical_alpha[qubit_1_positions] = physical_pair[0]
        physical_alpha[qubit_2_positions] = physical_pair[1]

        if self._is_iterative_sequential_basis():
            scales = self.iterative_action_scales[:, alpha_indices]
            if np.any(np.abs(scales) <= 0.0):
                raise ValueError(
                    "deterministic_alpha_controller requires nonzero action scales for alpha indices"
                )
            safe_scales = np.where(np.abs(scales) > 0.0, scales, 1.0)
            self.accumulated_action[:, alpha_indices] = physical_alpha[None, :] / safe_scales
        else:
            scales = self.iterative_action_scales[alpha_indices]
            if np.any(np.abs(scales) <= 0.0):
                raise ValueError(
                    "deterministic_alpha_controller requires nonzero action scales for alpha indices"
                )
            safe_scales = np.where(np.abs(scales) > 0.0, scales, 1.0)
            self.accumulated_action[alpha_indices] = physical_alpha / safe_scales

        self._deterministic_alpha_physical_command = physical_pair.astype(np.float64)

    def _toggling_z_segments(self) -> tuple[str, ...]:
        if self.control_model not in KAK_EXCHANGE_MODELS:
            return ()
        return tuple(
            segment
            for segment in self._kak_exchange_segment_sequence()
            if segment in self.kak_exchange_detuning_segments
        )

    def _toggling_z_projection_reduce_mode(self) -> str:
        mode = str(
            self.iterative_constant_config.get(
                "toggling_z_projection_reduce",
                self.iterative_constant_config.get("toggling_z_reduce", "segments"),
            )
        ).strip().lower().replace("-", "_")
        aliases = {
            "segment": "segments",
            "per_segment": "segments",
            "per_segments": "segments",
            "all_segments": "segments",
            "aggregate": "sum",
            "summed": "sum",
            "mean": "sum",
            "matched": "sum",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"segments", "sum"}:
            raise ValueError("iterative_constant.toggling_z_projection_reduce must be 'segments' or 'sum'")
        return mode

    def _toggling_z_projection_local_only(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "toggling_z_projection_local_only",
                False,
            )
        )

    def _toggling_projection_control_source(self) -> str:
        source = str(
            self.iterative_constant_config.get(
                "toggling_projection_control_source",
                self.iterative_constant_config.get(
                    "toggling_z_projection_control_source",
                    "base",
                ),
            )
        ).strip().lower().replace("-", "_")
        aliases = {
            "baseline": "base",
            "kak": "base",
            "kak_baseline": "base",
            "command": "current",
            "current_command": "current",
            "current_pulse": "current",
        }
        source = aliases.get(source, source)
        if source not in {"base", "current"}:
            raise ValueError(
                "iterative_constant.toggling_projection_control_source must be "
                "'base' or 'current'"
            )
        return source

    def _toggling_projection_reference_coefficients(self) -> np.ndarray:
        override = getattr(
            self,
            "_toggling_projection_reference_coefficients_override",
            None,
        )
        if override is not None:
            return np.asarray(override, dtype=float)
        if self._toggling_projection_control_source() == "current":
            return self.physical_coefficients
        return self.base_physical_coefficients

    def set_toggling_projection_reference_coefficients(
        self,
        coefficients: np.ndarray | None,
    ) -> None:
        self._toggling_projection_reference_coefficients_override = (
            None if coefficients is None else np.asarray(coefficients, dtype=float).copy()
        )

    def _include_local_action_toggling_projection_observation(self) -> bool:
        return bool(
            self.iterative_constant_config.get(
                "include_local_action_toggling_projection_observation",
                False,
            )
        )

    def _local_action_toggling_role(self) -> str:
        role = str(
            self.iterative_constant_config.get(
                "local_action_toggling_role",
                "gamma",
            )
        ).strip().lower().replace("-", "_")
        if role not in {"gamma", "phi", "x", "y"}:
            raise ValueError(
                "iterative_constant.local_action_toggling_role must be "
                "'gamma', 'phi', 'x', or 'y'"
            )
        return role

    def _local_action_toggling_projection_observation_dim(self) -> int:
        return 8 if self._include_local_action_toggling_projection_observation() else 0

    def _toggling_z_frame_point(self) -> str:
        value = str(self.iterative_constant_config.get("toggling_z_frame_point", "midpoint"))
        mode = value.strip().lower().replace("-", "_")
        aliases = {"mid": "midpoint", "middle": "midpoint", "post": "end", "after": "end", "pre": "start"}
        mode = aliases.get(mode, mode)
        if mode not in {"start", "midpoint", "end"}:
            raise ValueError("iterative_constant.toggling_z_frame_point must be 'start', 'midpoint', or 'end'")
        return mode

    def _toggling_z_projection_observation_dim(self) -> int:
        if not self._include_toggling_z_projection_observation():
            return 0
        if self._toggling_z_projection_reduce_mode() == "sum":
            return 2
        return 2 * len(self._toggling_z_segments())

    def _toggling_belief_observation_dim(self) -> int:
        return 4 if self._include_toggling_belief_observation() else 0

    def _toggling_z_observation_scale(self) -> float:
        scale = float(
            self.iterative_constant_config.get(
                "toggling_z_projection_scale",
                self.config.get("noise", {}).get(
                    "detuning_observation_scale",
                    self.config.get("noise", {}).get("detuning_std", 1.0),
                ),
            )
        )
        if scale <= 0.0:
            raise ValueError("iterative_constant.toggling_z_projection_scale must be positive")
        return scale

    def _active_iterative_basis_count(self) -> int:
        if self._is_iterative_constant() and self._is_iterative_sequential_basis():
            return min(self._current_iterative_basis_index() + 1, self.num_walsh_modes)
        return 1

    def _build_kak_exchange_control_hamiltonian_bins_for_coefficients(
        self,
        segment: str,
        active_basis: np.ndarray,
        active_coefficients: np.ndarray,
    ) -> list[np.ndarray]:
        hamiltonians = []
        for bin_index in range(self.num_time_bins):
            hamiltonian = np.zeros((4, 4), dtype=np.complex128)
            for coeff, basis_row in zip(active_coefficients, active_basis):
                if segment.startswith("sq"):
                    hamiltonian += basis_row[bin_index] * self._kak_exchange_local_hamiltonian(coeff, segment)
                elif segment.startswith("tq"):
                    hamiltonian += (
                        basis_row[bin_index]
                        * coeff[self._kak_exchange_tq_index(segment)]
                        * qops.EXCHANGE_XX_YY
                    )
                    detuning_indices = self._kak_exchange_tq_detuning_indices(segment)
                    if detuning_indices is not None:
                        hamiltonian += basis_row[bin_index] * (
                            coeff[detuning_indices[0]] * qops.Z1
                            + coeff[detuning_indices[1]] * qops.Z2
                        )
                else:
                    raise ValueError("segment must be one of sq1, tq1, sq2, tq2, sq3, tq3, sq4")
            hamiltonians.append(hamiltonian)
        return hamiltonians

    def _toggling_z_basis_operators(self) -> list[np.ndarray]:
        segments = self._toggling_z_segments()
        if not segments:
            return []
        active_modes = self._active_iterative_basis_count()
        active_basis = self.basis[:active_modes]
        reference_coefficients = self._toggling_projection_reference_coefficients()
        active_coefficients = reference_coefficients[:active_modes]
        cache_key = (
            active_modes,
            segments,
            self._toggling_z_frame_point(),
            active_coefficients.tobytes(),
        )
        if not hasattr(self, "_toggling_z_basis_cache"):
            self._toggling_z_basis_cache = {}
        if cache_key in self._toggling_z_basis_cache:
            return self._toggling_z_basis_cache[cache_key]

        sequence = self._kak_exchange_segment_sequence()
        segment_unitaries = []
        midpoint_unitaries = []
        for segment in sequence:
            hamiltonians = self._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                active_coefficients,
            )
            segment_unitaries.append(qops.propagate_unitary(hamiltonians, self.segment_time))
            midpoint_unitaries.append(qops.propagate_unitary(hamiltonians, 0.5 * self.segment_time))

        after_segments = [qops.II.copy() for _ in sequence]
        suffix = qops.II.copy()
        for index in range(len(sequence) - 1, -1, -1):
            after_segments[index] = suffix
            suffix = suffix @ segment_unitaries[index]

        frame_point = self._toggling_z_frame_point()
        operators = []
        for index, segment in enumerate(sequence):
            if segment not in segments:
                continue
            if frame_point == "start":
                frame = after_segments[index] @ segment_unitaries[index]
            elif frame_point == "midpoint":
                frame = after_segments[index] @ midpoint_unitaries[index]
            else:
                frame = after_segments[index]
            for pauli in (qops.Z1, qops.Z2):
                operator = frame @ pauli @ frame.conj().T
                operators.append(0.5 * (operator + operator.conj().T))
        self._toggling_z_basis_cache[cache_key] = operators
        return operators

    def _aggregate_toggling_z_basis_operators(self) -> list[np.ndarray]:
        operators = self._toggling_z_basis_operators()
        if not operators:
            return []
        weight = self.segment_time / max(self.final_time, np.finfo(float).eps)
        first = np.zeros_like(operators[0])
        second = np.zeros_like(operators[0])
        for index in range(0, len(operators), 2):
            first += weight * operators[index]
            second += weight * operators[index + 1]
        return [first, second]

    @classmethod
    def _local_pauli_component(cls, operator: np.ndarray) -> np.ndarray:
        result = np.zeros_like(operator, dtype=np.complex128)
        for _, pauli in cls._pauli_projection_basis()[:6]:
            denominator = np.vdot(pauli, pauli)
            coefficient = np.vdot(pauli, operator) / denominator
            result += coefficient * pauli
        result = 0.5 * (result + result.conj().T)
        # Purely nonlocal transported axes leave roundoff, not a local direction
        # that can safely be normalized by its own squared norm.
        source_norm_squared = float(np.vdot(operator, operator).real)
        local_norm_squared = float(np.vdot(result, result).real)
        if local_norm_squared <= LOCAL_PROJECTION_NULL_RTOL**2 * source_norm_squared:
            return np.zeros_like(result)
        return result

    def _toggling_z_projection_operators(self) -> list[np.ndarray]:
        operators = (
            self._aggregate_toggling_z_basis_operators()
            if self._toggling_z_projection_reduce_mode() == "sum"
            else self._toggling_z_basis_operators()
        )
        if self._toggling_z_projection_local_only():
            operators = [self._local_pauli_component(operator) for operator in operators]
        return operators

    def _toggling_z_projection_observation(self) -> np.ndarray:
        if not self._include_toggling_z_projection_observation():
            return np.array([], dtype=np.float64)
        operators = self._toggling_z_projection_operators()
        if self._toggling_z_projection_reduce_mode() == "sum":
            values = self._projection_values_for_operators(operators) if operators else np.zeros(2, dtype=float)
        else:
            values = self._projection_values_for_operators(operators) if operators else np.array([], dtype=float)
            values = values * self.final_time / max(self.segment_time, np.finfo(float).eps)
        return self._maybe_clip_detuning_feature(
            values / self._toggling_z_observation_scale(),
            "toggling_z_projection",
        )

    def _local_action_toggling_basis_operators(self) -> list[np.ndarray]:
        if not self._include_local_action_toggling_projection_observation():
            return []
        active_modes = self._active_iterative_basis_count()
        active_basis = self.basis[:active_modes]
        reference_coefficients = self._toggling_projection_reference_coefficients()
        active_coefficients = reference_coefficients[:active_modes]
        role = self._local_action_toggling_role()
        cache_key = (
            active_modes,
            role,
            self._toggling_z_frame_point(),
            active_coefficients.tobytes(),
        )
        if not hasattr(self, "_local_action_toggling_basis_cache"):
            self._local_action_toggling_basis_cache = {}
        if cache_key in self._local_action_toggling_basis_cache:
            return [
                value.copy()
                for value in self._local_action_toggling_basis_cache[cache_key]
            ]

        sequence = self._kak_exchange_segment_sequence()
        segment_unitaries = []
        midpoint_unitaries = []
        for segment in sequence:
            hamiltonians = self._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                active_coefficients,
            )
            segment_unitaries.append(qops.propagate_unitary(hamiltonians, self.segment_time))
            midpoint_unitaries.append(
                qops.propagate_unitary(hamiltonians, 0.5 * self.segment_time)
            )

        after_segments = [qops.II.copy() for _ in sequence]
        suffix = qops.II.copy()
        for index in range(len(sequence) - 1, -1, -1):
            after_segments[index] = suffix
            suffix = suffix @ segment_unitaries[index]

        midpoint_bin = min(self.num_time_bins // 2, self.num_time_bins - 1)
        effective = np.sum(
            active_coefficients * active_basis[:, midpoint_bin, None],
            axis=0,
        )
        role_offset = 2 if role == "gamma" else 4
        frame_point = self._toggling_z_frame_point()
        operators = []
        for index, segment in enumerate(sequence):
            if not segment.startswith("sq"):
                continue
            if frame_point == "start":
                frame = after_segments[index] @ segment_unitaries[index]
            elif frame_point == "midpoint":
                frame = after_segments[index] @ midpoint_unitaries[index]
            else:
                frame = after_segments[index]
            offset = self._kak_exchange_sq_offset(segment)
            for qubit_index in range(2):
                if role == "x":
                    source = qops.X1 if qubit_index == 0 else qops.X2
                elif role == "y":
                    source = qops.Y1 if qubit_index == 0 else qops.Y2
                else:
                    _, source = self._fixed_kak_control_axis(
                        effective,
                        offset + role_offset + qubit_index,
                    )
                transported = frame @ source @ frame.conj().T
                operators.append(
                    self._local_pauli_component(
                        0.5 * (transported + transported.conj().T)
                    )
                )
        self._local_action_toggling_basis_cache[cache_key] = [
            value.copy() for value in operators
        ]
        return operators

    def _local_action_toggling_projection_observation(self) -> np.ndarray:
        if not self._include_local_action_toggling_projection_observation():
            return np.array([], dtype=np.float64)
        operators = self._local_action_toggling_basis_operators()
        values = self._projection_values_for_operators(operators)
        values = values * self.final_time / max(
            self.segment_time,
            np.finfo(float).eps,
        )
        return self._maybe_clip_detuning_feature(
            values / self._toggling_z_observation_scale(),
            "local_action_toggling_projection",
        )

    def _fixed_kak_control_axis(
        self,
        coefficients: np.ndarray,
        coefficient_index: int,
    ) -> tuple[str, np.ndarray]:
        segment, role, qubit_index = self._kak_exchange_control_role(coefficient_index)
        if role == "exchange":
            return segment, qops.EXCHANGE_XX_YY
        if role == "alpha":
            return segment, qops.Z1 if qubit_index == 0 else qops.Z2

        offset = self._kak_exchange_sq_offset(segment)
        gamma = float(coefficients[offset + 2 + qubit_index])
        phi = float(coefficients[offset + 4 + qubit_index])
        x_operator = qops.X1 if qubit_index == 0 else qops.X2
        y_operator = qops.Y1 if qubit_index == 0 else qops.Y2
        if role == "gamma":
            axis = np.cos(phi) * x_operator + np.sin(phi) * y_operator
        else:
            gamma_sign = -1.0 if gamma < 0.0 else 1.0
            axis = gamma_sign * (-np.sin(phi) * x_operator + np.cos(phi) * y_operator)
        return segment, axis

    def _fixed_kak_action_toggling_operators(self) -> list[np.ndarray]:
        if self.control_model not in KAK_EXCHANGE_MODELS:
            raise ValueError("fixed KAK action toggling projections require a KAK exchange model")
        indices = self._fixed_kak_action_toggling_indices()
        if indices.size == 0:
            return []
        basis_indices = self._fixed_kak_action_toggling_basis_indices()
        reference = self._reference_coefficients()[: self.num_walsh_modes]
        pairs = tuple(zip(basis_indices.tolist(), indices.tolist()))
        cache_key = (pairs, reference.tobytes())
        if not hasattr(self, "_fixed_kak_action_toggling_cache"):
            self._fixed_kak_action_toggling_cache = {}
        if cache_key in self._fixed_kak_action_toggling_cache:
            return [value.copy() for value in self._fixed_kak_action_toggling_cache[cache_key]]

        active_basis = self.basis[: self.num_walsh_modes]
        sequence = self._kak_exchange_segment_sequence()
        dt = self.segment_time / self.num_time_bins
        bin_hamiltonians = {
            segment: self._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                reference,
            )
            for segment in sequence
        }
        bin_unitaries = {
            segment: [qops.la.expm(-1j * dt * value) for value in bin_hamiltonians[segment]]
            for segment in sequence
        }
        segment_unitaries = {}
        for segment in sequence:
            total = qops.II.copy()
            for unitary in bin_unitaries[segment]:
                total = unitary @ total
            segment_unitaries[segment] = total

        after_segments = {}
        suffix = qops.II.copy()
        for segment in reversed(sequence):
            after_segments[segment] = suffix
            suffix = suffix @ segment_unitaries[segment]

        operators = []
        for basis_index, coefficient_index in zip(basis_indices, indices):
            basis_row = self.basis[int(basis_index)]
            segment, _ = self._kak_exchange_control_role(int(coefficient_index))[:2]
            after_bin = after_segments[segment]
            response = np.zeros_like(qops.II)
            for bin_index in range(self.num_time_bins - 1, -1, -1):
                hamiltonian = bin_hamiltonians[segment][bin_index]
                effective = np.sum(
                    reference * active_basis[:, bin_index, None],
                    axis=0,
                )
                _, control_axis = self._fixed_kak_control_axis(effective, int(coefficient_index))
                midpoint = qops.la.expm(-0.5j * dt * hamiltonian)
                frame = after_bin @ midpoint
                transported = frame @ control_axis @ frame.conj().T
                response += basis_row[bin_index] * transported / self.num_time_bins
                after_bin = after_bin @ bin_unitaries[segment][bin_index]
            operators.append(0.5 * (response + response.conj().T))

        self._fixed_kak_action_toggling_cache[cache_key] = [value.copy() for value in operators]
        return operators

    def _fixed_kak_action_toggling_projection_observation(self) -> np.ndarray:
        if not self._include_fixed_kak_action_toggling_projection_observation():
            return np.array([], dtype=np.float64)
        operators = self._fixed_kak_action_toggling_operators()
        minimum_norm = float(
            self.iterative_constant_config.get(
                "fixed_kak_action_toggling_min_operator_norm",
                0.0,
            )
        )
        if minimum_norm < 0.0:
            raise ValueError("fixed KAK action toggling minimum operator norm must be nonnegative")
        active = [np.linalg.norm(operator) > minimum_norm for operator in operators]
        values = np.zeros(len(operators), dtype=np.float64)
        active_indices = [index for index, enabled in enumerate(active) if enabled]
        if active_indices:
            active_values = self._projection_values_for_operators(
                [operators[index] for index in active_indices]
            )
            values[active_indices] = active_values
        normalized = values / self._fixed_kak_action_toggling_projection_scales()
        return self._maybe_clip_detuning_feature(
            normalized,
            "fixed_kak_action_toggling_projection",
        )

    def _basis_conditioning_coefficients(self, basis_index: int) -> np.ndarray:
        active_modes = basis_index + 1
        coefficients = self.base_physical_coefficients[:active_modes].copy()
        if basis_index > 0:
            coefficients[:basis_index] = self.physical_coefficients[:basis_index]
        return coefficients

    def _basis_alpha_response_operators(
        self,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if self.control_model not in KAK_EXCHANGE_MODELS:
            raise ValueError("basis-alpha observations require a KAK exchange control model")
        if not self._is_iterative_sequential_basis():
            raise ValueError("basis-alpha observations require sequential Walsh-basis updates")

        basis_index = self._current_iterative_basis_index()
        active_basis = self.basis[: basis_index + 1]
        active_coefficients = self._basis_conditioning_coefficients(basis_index)
        prior_signature = active_coefficients[:basis_index].tobytes()
        cache_key = (basis_index, prior_signature)
        if not hasattr(self, "_basis_alpha_response_cache"):
            self._basis_alpha_response_cache = {}
        if cache_key in self._basis_alpha_response_cache:
            action_ops, noise_ops = self._basis_alpha_response_cache[cache_key]
            return [value.copy() for value in action_ops], [value.copy() for value in noise_ops]

        sequence = self._kak_exchange_segment_sequence()
        dt = self.segment_time / self.num_time_bins
        bin_hamiltonians = [
            self._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                active_coefficients,
            )
            for segment in sequence
        ]
        bin_unitaries = [
            [qops.la.expm(-1j * dt * hamiltonian) for hamiltonian in hamiltonians]
            for hamiltonians in bin_hamiltonians
        ]
        segment_unitaries = []
        for unitaries in bin_unitaries:
            segment_unitary = qops.II.copy()
            for unitary in unitaries:
                segment_unitary = unitary @ segment_unitary
            segment_unitaries.append(segment_unitary)

        after_segments = [qops.II.copy() for _ in sequence]
        suffix = qops.II.copy()
        for segment_index in range(len(sequence) - 1, -1, -1):
            after_segments[segment_index] = suffix
            suffix = suffix @ segment_unitaries[segment_index]

        action_ops = []
        noise_ops = [np.zeros_like(qops.II), np.zeros_like(qops.II)]
        basis_row = self.basis[basis_index]
        for segment_index, segment in enumerate(sequence):
            after_bin = after_segments[segment_index]
            bin_response = [[None, None] for _ in range(self.num_time_bins)]
            for bin_index in range(self.num_time_bins - 1, -1, -1):
                hamiltonian = bin_hamiltonians[segment_index][bin_index]
                unitary = bin_unitaries[segment_index][bin_index]
                for qubit_index, pauli in enumerate((qops.Z1, qops.Z2)):
                    derivative = qops.la.expm_frechet(
                        -1j * dt * hamiltonian,
                        -1j * dt * pauli,
                        compute_expm=False,
                    )
                    response = 1j * after_bin @ derivative @ unitary.conj().T @ after_bin.conj().T
                    bin_response[bin_index][qubit_index] = 0.5 * (
                        response + response.conj().T
                    ) / max(self.final_time, np.finfo(float).eps)
                after_bin = after_bin @ unitary

            if segment in self.kak_exchange_detuning_segments:
                for qubit_index in range(2):
                    noise_ops[qubit_index] += sum(
                        bin_response[bin_index][qubit_index]
                        for bin_index in range(self.num_time_bins)
                    )
            if segment.startswith("sq"):
                for qubit_index in range(2):
                    action_ops.append(
                        sum(
                            basis_row[bin_index] * bin_response[bin_index][qubit_index]
                            for bin_index in range(self.num_time_bins)
                        )
                    )

        self._basis_alpha_response_cache[cache_key] = (
            [value.copy() for value in action_ops],
            [value.copy() for value in noise_ops],
        )
        return action_ops, noise_ops

    def _basis_alpha_response_matrix(self, operators: list[np.ndarray]) -> np.ndarray:
        if self.use_superoperator:
            generators = [qops.liouvillian(operator, []) for operator in operators]
        else:
            generators = operators
        return np.column_stack([generator.reshape(-1) for generator in generators])

    def _basis_alpha_least_squares(self, rhs: np.ndarray) -> np.ndarray:
        action_ops, _ = self._basis_alpha_response_operators()
        matrix = self._basis_alpha_response_matrix(action_ops)
        rcond = float(self.iterative_constant_config.get("basis_alpha_lstsq_rcond", 1.0e-8))
        if rcond < 0.0:
            raise ValueError("iterative_constant.basis_alpha_lstsq_rcond must be non-negative")
        estimate, *_ = np.linalg.lstsq(matrix, np.asarray(rhs).reshape(-1), rcond=rcond)
        return np.real(estimate).astype(np.float64)

    def _basis_alpha_detuning_observation(self) -> np.ndarray:
        if not self._include_basis_alpha_detuning_observation():
            return np.array([], dtype=np.float64)
        _, noise_ops = self._basis_alpha_response_operators()
        if self.use_superoperator:
            noise_generators = [qops.liouvillian(operator, []) for operator in noise_ops]
        else:
            noise_generators = noise_ops
        noise_response = sum(
            detuning * generator
            for detuning, generator in zip(self.noise_sample.detuning, noise_generators)
        )
        estimate = self._basis_alpha_least_squares(-noise_response)
        return np.clip(
            estimate / self._basis_alpha_observation_scale("detuning"),
            -1.0,
            1.0,
        )

    def _basis_alpha_residual_observation(self) -> np.ndarray:
        if not self._include_basis_alpha_residual_observation():
            return np.array([], dtype=np.float64)
        estimate = self._basis_alpha_least_squares(self._residual_generator())
        return np.clip(
            estimate / self._basis_alpha_observation_scale("residual"),
            -1.0,
            1.0,
        )

    def _kak_exchange_control_role(self, coefficient_index: int) -> tuple[str, str, int]:
        if self.control_model not in KAK_EXCHANGE_MODELS:
            raise ValueError("basis-action-tangent observations require a KAK exchange control model")
        roles = ("alpha", "alpha", "gamma", "gamma", "phi", "phi")
        for segment in ("sq1", "sq2", "sq3", "sq4"):
            offset = self._kak_exchange_sq_offset(segment)
            relative_index = coefficient_index - offset
            if 0 <= relative_index < len(roles):
                return segment, roles[relative_index], relative_index % 2
        for segment in ("tq1", "tq2", "tq3"):
            if coefficient_index == self._kak_exchange_tq_index(segment):
                return segment, "exchange", 0
        raise ValueError(
            "basis-action-tangent observations only support SQ alpha/gamma/phi or TQ exchange "
            "coefficients; "
            f"got coefficient index {coefficient_index}"
        )

    def _kak_exchange_control_derivative(
        self,
        coefficients: np.ndarray,
        coefficient_index: int,
    ) -> tuple[str, np.ndarray]:
        segment, role, qubit_index = self._kak_exchange_control_role(coefficient_index)
        if role == "exchange":
            return segment, qops.EXCHANGE_XX_YY
        offset = self._kak_exchange_sq_offset(segment)
        if role == "alpha":
            return segment, qops.Z1 if qubit_index == 0 else qops.Z2

        gamma_index = offset + 2 + qubit_index
        phi_index = offset + 4 + qubit_index
        gamma = float(coefficients[gamma_index])
        phi = float(coefficients[phi_index])
        x_operator = qops.X1 if qubit_index == 0 else qops.X2
        y_operator = qops.Y1 if qubit_index == 0 else qops.Y2
        if role == "gamma":
            derivative = np.cos(phi) * x_operator + np.sin(phi) * y_operator
        else:
            derivative = gamma * (-np.sin(phi) * x_operator + np.cos(phi) * y_operator)
        return segment, derivative

    def _basis_action_tangent_projection_scales(self) -> np.ndarray:
        indices = self._basis_action_tangent_indices()
        configured = self.iterative_constant_config.get("basis_action_tangent_projection_scale")
        if configured is not None:
            values = np.asarray(configured, dtype=float)
            if values.ndim == 0:
                scales = np.full(indices.size, float(values), dtype=float)
            else:
                scales = values.reshape(-1)
                if scales.size != indices.size:
                    raise ValueError(
                        "iterative_constant.basis_action_tangent_projection_scale must be a scalar "
                        f"or have length {indices.size}"
                    )
        else:
            basis_index = self._current_iterative_basis_index()
            if self._is_iterative_sequential_basis():
                action_scales = self.iterative_action_scales[basis_index]
            else:
                action_scales = self.iterative_action_scales
            total_steps = self._current_iterative_basis_total_steps()
            scales = np.abs(action_scales[indices]) * total_steps
            role_overrides = {
                "alpha": self.iterative_constant_config.get(
                    "basis_action_tangent_alpha_projection_scale"
                ),
                "gamma": self.iterative_constant_config.get(
                    "basis_action_tangent_gamma_projection_scale"
                ),
                "phi": self.iterative_constant_config.get(
                    "basis_action_tangent_phi_projection_scale"
                ),
            }
            for position, index in enumerate(indices):
                _, role, _ = self._kak_exchange_control_role(int(index))
                if role_overrides[role] is not None:
                    scales[position] = float(role_overrides[role])
        if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("basis-action-tangent projection scales must be finite and positive")
        return scales.astype(np.float64)

    def _basis_action_tangent_response_operators(self) -> list[np.ndarray]:
        if self.control_model not in KAK_EXCHANGE_MODELS:
            raise ValueError("basis-action-tangent observations require a KAK exchange control model")
        if not self._is_iterative_sequential_basis():
            raise ValueError("basis-action-tangent observations require sequential Walsh-basis updates")

        basis_index = self._current_iterative_basis_index()
        active_modes = basis_index + 1
        active_basis = self.basis[:active_modes]
        # The tangent frame uses commanded controls, including fixed prior-stage
        # actions, but deliberately excludes the sampled detuning.
        active_coefficients = self.physical_coefficients[:active_modes].copy()
        indices = self._basis_action_tangent_indices()
        cache_key = (basis_index, tuple(indices.tolist()), active_coefficients.tobytes())
        if not hasattr(self, "_basis_action_tangent_cache"):
            self._basis_action_tangent_cache = {}
        if cache_key in self._basis_action_tangent_cache:
            return [value.copy() for value in self._basis_action_tangent_cache[cache_key]]

        sequence = self._kak_exchange_segment_sequence()
        dt = self.segment_time / self.num_time_bins
        bin_hamiltonians = [
            self._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                active_coefficients,
            )
            for segment in sequence
        ]
        bin_unitaries = [
            [qops.la.expm(-1j * dt * hamiltonian) for hamiltonian in hamiltonians]
            for hamiltonians in bin_hamiltonians
        ]
        segment_unitaries = []
        for unitaries in bin_unitaries:
            segment_unitary = qops.II.copy()
            for unitary in unitaries:
                segment_unitary = unitary @ segment_unitary
            segment_unitaries.append(segment_unitary)

        after_segments = [qops.II.copy() for _ in sequence]
        suffix = qops.II.copy()
        for segment_index in range(len(sequence) - 1, -1, -1):
            after_segments[segment_index] = suffix
            suffix = suffix @ segment_unitaries[segment_index]

        operators_by_index = {}
        basis_row = self.basis[basis_index]
        current_basis_coefficients = active_coefficients[basis_index]
        for segment_index, segment in enumerate(sequence):
            segment_indices = [
                int(index)
                for index in indices
                    if self._kak_exchange_control_role(int(index))[0] == segment
            ]
            if not segment_indices:
                continue
            derivatives = {
                    index: self._kak_exchange_control_derivative(
                    current_basis_coefficients,
                    index,
                )[1]
                for index in segment_indices
            }
            responses = {index: np.zeros_like(qops.II) for index in segment_indices}
            after_bin = after_segments[segment_index]
            for bin_index in range(self.num_time_bins - 1, -1, -1):
                hamiltonian = bin_hamiltonians[segment_index][bin_index]
                unitary = bin_unitaries[segment_index][bin_index]
                for index, control_derivative in derivatives.items():
                    derivative = qops.la.expm_frechet(
                        -1j * dt * hamiltonian,
                        -1j * dt * basis_row[bin_index] * control_derivative,
                        compute_expm=False,
                    )
                    response = (
                        1j
                        * after_bin
                        @ derivative
                        @ unitary.conj().T
                        @ after_bin.conj().T
                        / max(self.final_time, np.finfo(float).eps)
                    )
                    responses[index] += 0.5 * (response + response.conj().T)
                after_bin = after_bin @ unitary
            operators_by_index.update(responses)

        operators = [operators_by_index[int(index)] for index in indices]
        self._basis_action_tangent_cache[cache_key] = [value.copy() for value in operators]
        return operators

    def _basis_action_tangent_projection_observation(self) -> np.ndarray:
        if not self._include_basis_action_tangent_projection_observation():
            return np.array([], dtype=np.float64)
        values = self._projection_values_for_operators(self._basis_action_tangent_response_operators())
        scales = self._basis_action_tangent_projection_scales()
        return np.clip(values / scales, -1.0, 1.0).astype(np.float64)

    def _basis_action_tangent_authority_observation(self) -> np.ndarray:
        if not self._include_basis_action_tangent_authority_observation():
            return np.array([], dtype=np.float64)
        operators = self._basis_action_tangent_response_operators()
        if self.use_superoperator:
            generators = [qops.liouvillian(operator, []) for operator in operators]
            reference = qops.liouvillian(qops.Z1, [])
        else:
            generators = operators
            reference = qops.Z1
        reference_norm = max(float(np.linalg.norm(reference)), np.finfo(float).eps)
        generator_scale = float(
            self.iterative_constant_config.get(
                "basis_action_tangent_authority_scale",
                self.config.get("noise", {}).get(
                    "detuning_observation_scale",
                    self.config.get("noise", {}).get("detuning_std", 1.0),
                ),
            )
        )
        if not np.isfinite(generator_scale) or generator_scale <= 0.0:
            raise ValueError("iterative_constant.basis_action_tangent_authority_scale must be positive")
        projection_scales = self._basis_action_tangent_projection_scales()
        values = np.array(
            [
                projection_scale * float(np.linalg.norm(generator))
                / (generator_scale * reference_norm)
                for projection_scale, generator in zip(projection_scales, generators)
            ],
            dtype=np.float64,
        )
        return np.clip(values, 0.0, 1.0)

    def _toggling_detuning_belief_fit(self) -> tuple[np.ndarray, float, float]:
        operators = self._aggregate_toggling_z_basis_operators()
        if not operators:
            return np.zeros(2, dtype=np.float64), 1.0, 0.0
        generator = self._residual_generator()
        if self.use_superoperator:
            basis_generators = [qops.liouvillian(operator, []) for operator in operators]
        else:
            basis_generators = operators
        matrix = np.column_stack([basis_generator.reshape(-1) for basis_generator in basis_generators])
        rhs = generator.reshape(-1)
        estimate, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        fitted = matrix @ estimate
        rhs_norm = max(float(np.linalg.norm(rhs)), np.finfo(float).eps)
        relative_residual = float(np.linalg.norm(rhs - fitted) / rhs_norm)
        singular_values = np.linalg.svd(matrix, compute_uv=False)
        if singular_values.size == 0 or singular_values[0] <= 0.0:
            condition_feature = 0.0
        else:
            condition_feature = float(np.clip(singular_values[-1] / singular_values[0], 0.0, 1.0))
        return (-np.real(estimate)).astype(np.float64), relative_residual, condition_feature

    def _toggling_belief_observation(self) -> np.ndarray:
        if not self._include_toggling_belief_observation():
            return np.array([], dtype=np.float64)
        estimate, relative_residual, condition_feature = self._toggling_detuning_belief_fit()
        return np.array(
            [
                *np.clip(estimate / self._detuning_estimate_scale(), -1.0, 1.0),
                np.clip(relative_residual, 0.0, 1.0),
                condition_feature,
            ],
            dtype=np.float64,
        )

    def _fidelity_feature_observation(self) -> np.ndarray:
        if not self._include_fidelity_observation():
            return np.array([], dtype=np.float64)
        average_gate_fidelity = (
            qops.average_gate_fidelity_from_process_trace(self.fidelity, 4)
            if self.use_superoperator
            else qops.average_gate_fidelity_from_unitary_fidelity(self.fidelity, 4)
        )
        feature_mode = str(
            self.iterative_constant_config.get("detuning_estimator_fidelity_feature", "log_infidelity")
        ).strip().lower()
        if feature_mode in {"fidelity", "average_gate_fidelity", "avg_fidelity"}:
            return np.array([average_gate_fidelity], dtype=np.float64)
        if feature_mode not in {"log_infidelity", "neg_log_infidelity", "minus_log_infidelity"}:
            raise ValueError(
                "iterative_constant.detuning_estimator_fidelity_feature must be "
                "'log_infidelity' or 'average_gate_fidelity'"
            )
        infidelity = max(1.0 - average_gate_fidelity, self.reward_eps)
        value = -np.log10(infidelity)
        scale = float(self.iterative_constant_config.get("log_infidelity_observation_scale", 8.0))
        if scale <= 0.0:
            raise ValueError("iterative_constant.log_infidelity_observation_scale must be positive")
        return np.array([value / scale], dtype=np.float64)

    def _detuning_estimator_base_features(self) -> np.ndarray:
        parts = self._iterative_extra_observation()
        parts.extend(
            [
                self._residual_projection_observation(),
                self._fidelity_feature_observation(),
                self._tied_alpha_physical_accumulated_action(),
                self._tq_detuning_physical_accumulated_action(),
                self._extra_trainable_accumulated_action_observation(),
                self._full_kak_observation(),
                self._toggling_z_projection_observation(),
                self._local_action_toggling_projection_observation(),
                self._fixed_kak_action_toggling_projection_observation(),
                self._basis_alpha_detuning_observation(),
                self._basis_alpha_residual_observation(),
                self._basis_action_tangent_projection_observation(),
                self._basis_action_tangent_authority_observation(),
                self._toggling_belief_observation(),
                self._sensitivity_detuning_observation(),
                self._detuning_belief_observation(),
            ]
        )
        return np.concatenate(parts).astype(np.float64)

    def _push_detuning_estimator_history(self, feature: np.ndarray) -> None:
        history_length = self._detuning_estimator_history_length()
        if history_length <= 0:
            return
        if not hasattr(self, "_detuning_estimator_history"):
            self._detuning_estimator_history = []
        self._detuning_estimator_history.insert(0, np.asarray(feature, dtype=np.float64).copy())
        del self._detuning_estimator_history[history_length:]

    def _detuning_estimator_observation(self) -> np.ndarray:
        current = self._detuning_estimator_base_features()
        history_length = self._detuning_estimator_history_length()
        if history_length <= 0:
            return current.astype(np.float32)
        history = list(getattr(self, "_detuning_estimator_history", []))[:history_length]
        while len(history) < history_length:
            history.append(np.zeros_like(current))
        return np.concatenate([current, *history]).astype(np.float32)

    def _iterative_extra_observation(self) -> list[np.ndarray]:
        parts = []
        if bool(self.iterative_constant_config.get("include_step_index", False)):
            parts.append(np.array([self.current_step / self._episode_horizon()], dtype=np.float64))
        if bool(self.iterative_constant_config.get("include_basis_index", False)):
            denominator = max(1, self.num_walsh_modes - 1)
            parts.append(np.array([self._current_iterative_basis_index() / denominator], dtype=np.float64))
        if bool(self.iterative_constant_config.get("include_basis_step_index", False)):
            denominator = max(1, self._current_iterative_basis_total_steps())
            parts.append(np.array([self._current_iterative_basis_step() / denominator], dtype=np.float64))
        if bool(self.iterative_constant_config.get("include_noise_observation", False)):
            parts.append(self.noise_model.normalized_vector(self.noise_sample))
        if bool(self.iterative_constant_config.get("include_detuning_observation", False)):
            parts.append(
                self._maybe_clip_detuning_feature(
                    self.noise_sample.detuning / self.noise_model.detuning_scale,
                    "detuning",
                )
            )
        if bool(self.iterative_constant_config.get("include_kak_alpha_observation", False)):
            parts.append(self._normalized_kak_alpha_observation())
        return parts

    def _normalized_kak_alpha_observation(self) -> np.ndarray:
        alpha_indices = self._alpha_indices()
        analytic = self._reference_coefficients()[0, alpha_indices]
        observation_scale = self.iterative_constant_config.get("kak_alpha_observation_scale")
        if observation_scale is not None:
            scale = float(observation_scale)
            if scale <= 0.0:
                raise ValueError("iterative_constant.kak_alpha_observation_scale must be positive")
            return (analytic / scale).astype(np.float64)

        if self._is_iterative_sequential_basis():
            basis_index = self._current_iterative_basis_index()
            scales = self.iterative_action_scales[basis_index, alpha_indices]
        else:
            scales = self.iterative_action_scales[alpha_indices]
        safe_scales = np.where(np.abs(scales) > 0.0, scales, 1.0)
        return (analytic / safe_scales).astype(np.float64)

    def _include_extra_trainable_accumulated_action_observation(self) -> bool:
        return (
            bool(self.iterative_constant_config.get("include_extra_accumulated_action_observation", False))
            and self._additional_trainable_indices().size > 0
        )

    def _extra_trainable_accumulated_action_dim(self) -> int:
        if not self._include_extra_trainable_accumulated_action_observation():
            return 0
        if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
            return self.num_walsh_modes * self._additional_trainable_indices().size
        return self._additional_trainable_indices().size

    def _extra_trainable_accumulated_action_observation(self) -> np.ndarray:
        if not self._include_extra_trainable_accumulated_action_observation():
            return np.array([], dtype=np.float64)
        extra_indices = self._additional_trainable_indices()
        if self._is_iterative_sequential_basis():
            if bool(self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)):
                actions = self.accumulated_action[:, extra_indices]
            else:
                basis_index = self._current_iterative_basis_index()
                actions = self.accumulated_action[basis_index : basis_index + 1, extra_indices]
        else:
            actions = self.accumulated_action[extra_indices][None, :]
        scale = float(
            self.iterative_constant_config.get(
                "extra_accumulated_action_observation_scale",
                max(1, self._current_iterative_basis_total_steps()),
            )
        )
        if scale <= 0.0:
            raise ValueError("iterative_constant.extra_accumulated_action_observation_scale must be positive")
        return (actions / scale).reshape(-1).astype(np.float64)

    def _full_kak_observation_dim(self) -> int:
        return self.coefficient_dim if bool(self.iterative_constant_config.get("include_full_kak_observation", False)) else 0

    def _full_kak_observation_scales(self) -> np.ndarray:
        configured = self.iterative_constant_config.get(
            "full_kak_observation_scale",
            self.iterative_constant_config.get("kak_alpha_observation_scale", 1.0e8),
        )
        scales = np.asarray(configured, dtype=float)
        if scales.ndim == 0:
            scales = np.full(self.coefficient_dim, float(scales), dtype=float)
        else:
            scales = scales.reshape(-1)
            if scales.size != self.coefficient_dim:
                raise ValueError(
                    "iterative_constant.full_kak_observation_scale must be a scalar or "
                    f"have length {self.coefficient_dim}"
                )
        if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("full KAK observation scales must be finite and positive")
        return scales

    def _full_kak_observation(self) -> np.ndarray:
        if not bool(self.iterative_constant_config.get("include_full_kak_observation", False)):
            return np.array([], dtype=np.float64)
        coefficients = self._reference_coefficients()[0]
        return np.clip(coefficients / self._full_kak_observation_scales(), -1.0, 1.0).astype(
            np.float64
        )

    def _sensitivity_projection_mode(self) -> str:
        mode = str(
            self.iterative_constant_config.get(
                "sensitivity_projection",
                self.iterative_constant_config.get("residual_projection", "full_pauli"),
            )
        )
        mode = mode.strip().lower().replace("-", "_")
        aliases = {
            "z": "local_z",
            "z_projection": "local_z",
            "pauli": "full_pauli",
            "full_pauli_projection": "full_pauli",
            "pauli_generator": "full_pauli",
            "ptm": "full_pauli",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"local_z", "full_pauli"}:
            raise ValueError("iterative_constant.sensitivity_projection must be 'local_z' or 'full_pauli'")
        return mode

    def _sensitivity_detuning_observation_dim(self) -> int:
        if not bool(self.iterative_constant_config.get("include_sensitivity_detuning_observation", False)):
            return 0
        dim = 2
        if bool(self.iterative_constant_config.get("include_sensitivity_fit_diagnostics", False)):
            dim += 2
        return dim

    def _detuning_belief_observation_dim(self) -> int:
        return 4 if bool(self.iterative_constant_config.get("include_detuning_belief_observation", False)) else 0

    def _detuning_estimate_scale(self) -> float:
        scale = float(
            self.iterative_constant_config.get(
                "detuning_estimate_observation_scale",
                self.config.get("noise", {}).get(
                    "detuning_observation_scale",
                    self.config.get("noise", {}).get("detuning_std", 1.0),
                ),
            )
        )
        if scale <= 0.0:
            raise ValueError("iterative_constant.detuning_estimate_observation_scale must be positive")
        return scale

    def _propagated_operator_for_detuning(
        self,
        coefficients: np.ndarray,
        detuning: np.ndarray,
    ) -> np.ndarray:
        old_coefficients = self.physical_coefficients
        old_control_error = self.control_error_coefficients
        old_noise_sample = self.noise_sample
        try:
            self.physical_coefficients = np.asarray(coefficients, dtype=float).copy()
            self.control_error_coefficients = np.zeros_like(self.physical_coefficients)
            self.noise_sample = NoiseSample(
                np.asarray(detuning, dtype=float).copy(),
                old_noise_sample.relaxation_rates.copy(),
                old_noise_sample.dephasing_rates.copy(),
            )
            hamiltonians = self._build_hamiltonian_bins()
            if self.use_superoperator:
                return qops.propagate_superoperator(
                    hamiltonians,
                    self.final_time,
                    two_qubit_jump_ops(self.noise_sample),
                ) @ qops.unitary_to_superoperator(self.initial)
            return qops.propagate_unitary(hamiltonians, self.final_time) @ self.initial
        finally:
            self.physical_coefficients = old_coefficients
            self.control_error_coefficients = old_control_error
            self.noise_sample = old_noise_sample

    def _baseline_detuning_sensitivity_fit(self) -> tuple[np.ndarray, float, float]:
        projection_mode = self._sensitivity_projection_mode()
        if not hasattr(self, "_baseline_detuning_sensitivity_cache"):
            self._baseline_detuning_sensitivity_cache = {}
        active_modes = (
            min(self._current_iterative_basis_index() + 1, self.num_walsh_modes)
            if self._is_iterative_sequential_basis()
            else 1
        )
        cache_key = (projection_mode, active_modes)
        if cache_key not in self._baseline_detuning_sensitivity_cache:
            epsilon = float(
                self.iterative_constant_config.get(
                    "sensitivity_detuning_epsilon",
                    max(1.0, 0.02 * float(self.config.get("noise", {}).get("detuning_std", 1.0))),
                )
            )
            if epsilon <= 0.0:
                raise ValueError("iterative_constant.sensitivity_detuning_epsilon must be positive")
            coefficients = self.base_physical_coefficients
            zero = np.zeros(2, dtype=float)
            base_operator = self._propagated_operator_for_detuning(coefficients, zero)
            base_projection = self._residual_projection_values(base_operator, projection_mode)
            columns = []
            for qubit_index in range(2):
                detuning = np.zeros(2, dtype=float)
                detuning[qubit_index] = epsilon
                operator = self._propagated_operator_for_detuning(coefficients, detuning)
                projection = self._residual_projection_values(operator, projection_mode)
                columns.append((projection - base_projection) / epsilon)
            sensitivity = np.column_stack(columns)
            self._baseline_detuning_sensitivity_cache[cache_key] = (base_projection, sensitivity)

        base_projection, sensitivity = self._baseline_detuning_sensitivity_cache[cache_key]
        current_projection = self._residual_projection_values(projection_mode=projection_mode)
        centered = current_projection - base_projection
        estimate, *_ = np.linalg.lstsq(sensitivity, centered, rcond=None)
        residual = centered - sensitivity @ estimate
        centered_norm = max(float(np.linalg.norm(centered)), np.finfo(float).eps)
        relative_residual = float(np.linalg.norm(residual) / centered_norm)
        singular_values = np.linalg.svd(sensitivity, compute_uv=False)
        if singular_values.size == 0 or singular_values[0] <= 0.0:
            condition_feature = 0.0
        else:
            condition = singular_values[-1] / singular_values[0]
            condition_feature = float(np.clip(condition, 0.0, 1.0))
        return estimate.astype(np.float64), relative_residual, condition_feature

    def _sensitivity_detuning_observation(self) -> np.ndarray:
        if not bool(self.iterative_constant_config.get("include_sensitivity_detuning_observation", False)):
            return np.array([], dtype=np.float64)
        estimate, relative_residual, condition_feature = self._baseline_detuning_sensitivity_fit()
        values = list(np.clip(estimate / self._detuning_estimate_scale(), -1.0, 1.0))
        if bool(self.iterative_constant_config.get("include_sensitivity_fit_diagnostics", False)):
            values.extend([np.clip(relative_residual, 0.0, 1.0), condition_feature])
        return np.array(values, dtype=np.float64)

    def _detuning_belief_observation(self) -> np.ndarray:
        if not bool(self.iterative_constant_config.get("include_detuning_belief_observation", False)):
            return np.array([], dtype=np.float64)
        estimate, relative_residual, condition_feature = self._baseline_detuning_sensitivity_fit()
        return np.array(
            [
                *np.clip(estimate / self._detuning_estimate_scale(), -1.0, 1.0),
                np.clip(relative_residual, 0.0, 1.0),
                condition_feature,
            ],
            dtype=np.float64,
        )

    def _observation_size(self) -> int:
        if self.observation_mode == "paper_static_unitary_38":
            return 38 + int(self.paper_include_step_index)
        if self.observation_mode in {
            "iterative_operator_accumulated_action",
            "iterative_operator_accumulated_action_magphase",
        }:
            matrix_size = self._operator_dim() ** 2
            return self._iterative_extra_observation_dim() + 2 * (2 * matrix_size) + self._observed_accumulated_action_dim()
        if self.observation_mode == "iterative_control_features":
            return self._iterative_extra_observation_dim() + self._observed_accumulated_action_dim()
        if self.observation_mode == "iterative_detuning_estimator_features":
            return self._detuning_estimator_observation_dim()
        matrix_size = self._operator_dim() ** 2
        noise_size = 0
        if self.noise_model.enabled:
            if self.noise_observability == "observed":
                noise_size = 6
            elif self.noise_observability == "observed_without_detuning":
                noise_size = 4
            elif self.noise_observability == "observed_detuning_std":
                noise_size = 6
        return 1 + noise_size + 2 * (2 * matrix_size)

    def observation_metadata(self) -> dict:
        return {
            "mode": self.observation_mode,
            "dimension": int(self.observation_space.shape[0]),
            "operator_dim": self._operator_dim(),
            "uses_superoperator": bool(self.use_superoperator),
            "noise_observability": self.noise_observability,
            "components": self._observation_components(),
        }

    @staticmethod
    def _observation_component(name: str, dim: int, **details) -> dict:
        component = {"name": name, "dim": int(dim)}
        component.update(details)
        return component

    def _observation_components(self) -> list[dict]:
        matrix_size = self._operator_dim() ** 2
        encoded_matrix_dim = 2 * matrix_size
        if self.observation_mode == "paper_static_unitary_38":
            components = []
            if self.paper_include_step_index:
                components.append(self._observation_component("step_index", 1, normalized=True))
            components.extend(
                [
                    self._observation_component(
                        "noise_vector",
                        6,
                        source="noise_model.normalized_vector",
                    ),
                    self._observation_component(
                        "relative_unitary_magnitude_phase",
                        32,
                        source="target @ initial_dagger",
                    ),
                ]
            )
            return components

        if self.observation_mode in {
            "iterative_operator_accumulated_action",
            "iterative_operator_accumulated_action_magphase",
        }:
            encoding = (
                "magnitude_phase"
                if self.observation_mode == "iterative_operator_accumulated_action_magphase"
                else "real_imag"
            )
            components = []
            if bool(self.iterative_constant_config.get("include_step_index", False)):
                components.append(self._observation_component("step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_index", False)):
                components.append(self._observation_component("basis_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_step_index", False)):
                components.append(self._observation_component("basis_step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_noise_observation", False)):
                components.append(
                    self._observation_component(
                        "noise_vector",
                        3 * self.noise_model.n_qubits,
                        source="noise_model.normalized_vector",
                    )
                )
            if bool(self.iterative_constant_config.get("include_detuning_observation", False)):
                components.append(
                    self._observation_component(
                        "detuning",
                        self.noise_model.n_qubits,
                        normalized_by="noise.detuning_observation_scale",
                        clipped=self._detuning_feature_clipping_enabled("detuning"),
                    )
                )
            if bool(self.iterative_constant_config.get("include_kak_alpha_observation", False)):
                components.append(
                    self._observation_component(
                        "kak_alpha_baseline",
                        self._alpha_indices().size,
                        normalized_by=self.iterative_constant_config.get(
                            "kak_alpha_observation_scale",
                            "iterative_action_scales",
                        ),
                        alpha_indices=self._alpha_indices().tolist(),
                    )
                )
            components.extend(
                [
                    self._observation_component(
                        "current_operator",
                        encoded_matrix_dim,
                        encoding=encoding,
                    ),
                    self._observation_component(
                        "residual_operator",
                        encoded_matrix_dim,
                        encoding=encoding,
                    ),
                    self._observation_component(
                        "accumulated_action",
                        self._observed_accumulated_action_dim(),
                        observe_all_basis=bool(
                            self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
                        ),
                        observe_full=bool(
                            self.iterative_constant_config.get("observe_full_accumulated_action", False)
                        ),
                        observe_physical=bool(
                            self.iterative_constant_config.get("observe_physical_accumulated_action", False)
                        ),
                        normalized_by=self.iterative_constant_config.get(
                            "accumulated_action_observation_scale"
                        ),
                    ),
                ]
            )
            return components

        if self.observation_mode == "iterative_control_features":
            components = []
            if bool(self.iterative_constant_config.get("include_step_index", False)):
                components.append(self._observation_component("step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_index", False)):
                components.append(self._observation_component("basis_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_step_index", False)):
                components.append(self._observation_component("basis_step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_noise_observation", False)):
                components.append(
                    self._observation_component(
                        "noise_vector",
                        3 * self.noise_model.n_qubits,
                        source="noise_model.normalized_vector",
                    )
                )
            if bool(self.iterative_constant_config.get("include_detuning_observation", False)):
                components.append(
                    self._observation_component(
                        "detuning",
                        self.noise_model.n_qubits,
                        normalized_by="noise.detuning_observation_scale",
                        clipped=self._detuning_feature_clipping_enabled("detuning"),
                    )
                )
            if bool(self.iterative_constant_config.get("include_kak_alpha_observation", False)):
                components.append(
                    self._observation_component(
                        "kak_alpha_baseline",
                        self._alpha_indices().size,
                        normalized_by=self.iterative_constant_config.get(
                            "kak_alpha_observation_scale",
                            "iterative_action_scales",
                        ),
                        alpha_indices=self._alpha_indices().tolist(),
                    )
                )
            components.append(
                self._observation_component(
                    "accumulated_action",
                    self._observed_accumulated_action_dim(),
                    observe_all_basis=bool(
                        self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
                    ),
                    observe_full=bool(
                        self.iterative_constant_config.get("observe_full_accumulated_action", False)
                    ),
                    observe_physical=bool(
                        self.iterative_constant_config.get("observe_physical_accumulated_action", False)
                    ),
                    normalized_by=self.iterative_constant_config.get(
                        "accumulated_action_observation_scale"
                    ),
                )
            )
            return components

        if self.observation_mode == "iterative_detuning_estimator_features":
            components = []
            if bool(self.iterative_constant_config.get("include_step_index", False)):
                components.append(self._observation_component("step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_index", False)):
                components.append(self._observation_component("basis_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_basis_step_index", False)):
                components.append(self._observation_component("basis_step_index", 1, normalized=True))
            if bool(self.iterative_constant_config.get("include_noise_observation", False)):
                components.append(
                    self._observation_component(
                        "noise_vector",
                        3 * self.noise_model.n_qubits,
                        source="noise_model.normalized_vector",
                    )
                )
            if bool(self.iterative_constant_config.get("include_detuning_observation", False)):
                components.append(
                    self._observation_component(
                        "detuning",
                        self.noise_model.n_qubits,
                        normalized_by="noise.detuning_observation_scale",
                        clipped=self._detuning_feature_clipping_enabled("detuning"),
                    )
                )
            if bool(self.iterative_constant_config.get("include_kak_alpha_observation", False)):
                components.append(
                    self._observation_component(
                        "kak_alpha_baseline",
                        self._alpha_indices().size,
                        normalized_by=self.iterative_constant_config.get(
                            "kak_alpha_observation_scale",
                            "iterative_action_scales",
                        ),
                        alpha_indices=self._alpha_indices().tolist(),
                    )
                )
            if self._residual_projection_dim() > 0:
                components.append(
                    self._observation_component(
                        f"{self._residual_projection_mode()}_residual_projection",
                        self._residual_projection_dim(),
                        source="log(residual_superoperator)",
                        normalized_by=self.iterative_constant_config.get(
                            "z_projection_observation_scale",
                            self.config.get("noise", {}).get("detuning_observation_scale", "detuning_std"),
                        ),
                        clipped=self._detuning_feature_clipping_enabled("residual_projection"),
                    )
                )
            if self._include_fidelity_observation():
                components.append(
                    self._observation_component(
                        "log_infidelity",
                        1,
                        source="current average gate fidelity",
                        normalized_by=self.iterative_constant_config.get(
                            "log_infidelity_observation_scale",
                            8.0,
                        ),
                    )
                )
            if self._include_alpha_accumulated_action_observation():
                components.append(
                    self._observation_component(
                        (
                            "alpha_physical_accumulated_action"
                            if self._observe_untied_alpha_accumulated_action()
                            else "tied_alpha_physical_accumulated_action"
                        ),
                        self._tied_alpha_physical_accumulated_action_dim(),
                        observe_all_basis=bool(
                            self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
                        ),
                        observe_untied=bool(self._observe_untied_alpha_accumulated_action()),
                        normalized_by=self.iterative_constant_config.get(
                            "accumulated_action_observation_scale"
                        ),
                    )
                )
            if self._include_tq_detuning_action_observation():
                components.append(
                    self._observation_component(
                        "tq_detuning_physical_accumulated_action",
                        self._tq_detuning_physical_accumulated_action_dim(),
                        observe_all_basis=bool(
                            self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
                        ),
                        normalized_by=self.iterative_constant_config.get(
                            "tq_detuning_action_observation_scale",
                            self.iterative_constant_config.get("tq_detuning_alpha_scale", "noise.detuning_std"),
                        ),
                        coefficient_indices=self._tq_detuning_indices().tolist(),
                    )
                )
            if self._include_extra_trainable_accumulated_action_observation():
                components.append(
                    self._observation_component(
                        "extra_trainable_accumulated_action",
                        self._extra_trainable_accumulated_action_dim(),
                        observe_all_basis=bool(
                            self.iterative_constant_config.get("observe_all_basis_accumulated_action", False)
                        ),
                        normalized_by=self.iterative_constant_config.get(
                            "extra_accumulated_action_observation_scale",
                            "iterative_basis_total_steps",
                        ),
                        coefficient_indices=self._additional_trainable_indices().tolist(),
                    )
                )
            if bool(self.iterative_constant_config.get("include_full_kak_observation", False)):
                components.append(
                    self._observation_component(
                        "full_kak_baseline",
                        self._full_kak_observation_dim(),
                        normalized_by=self.iterative_constant_config.get(
                            "full_kak_observation_scale",
                            self.iterative_constant_config.get("kak_alpha_observation_scale", 1.0e8),
                        ),
                    )
                )
            if self._include_toggling_z_projection_observation():
                local_only = self._toggling_z_projection_local_only()
                components.append(
                    self._observation_component(
                        (
                            f"local_toggling_z_{self._toggling_z_projection_reduce_mode()}_projection"
                            if local_only
                            else f"toggling_z_{self._toggling_z_projection_reduce_mode()}_projection"
                        ),
                        self._toggling_z_projection_observation_dim(),
                        source=(
                            "log(residual_superoperator) projected onto the weight-one local-Pauli "
                            "part of toggling-frame Z axes"
                            if local_only
                            else "log(residual_superoperator) projected onto toggling-frame Z axes"
                        ),
                        normalized_by=self.iterative_constant_config.get(
                            "toggling_z_projection_scale",
                            self.config.get("noise", {}).get("detuning_observation_scale", "detuning_std"),
                        ),
                        segments=self._toggling_z_segments(),
                        frame_point=self._toggling_z_frame_point(),
                        control_source=self._toggling_projection_control_source(),
                        local_only=local_only,
                        local_measurement_basis=(
                            [name for name, _ in self._pauli_projection_basis()[:6]]
                            if local_only
                            else None
                        ),
                        clipped=self._detuning_feature_clipping_enabled("toggling_z_projection"),
                    )
                )
            if self._include_local_action_toggling_projection_observation():
                role = self._local_action_toggling_role()
                components.append(
                    self._observation_component(
                        f"local_toggling_{role}_segments_projection",
                        self._local_action_toggling_projection_observation_dim(),
                        source=(
                            "log(residual_superoperator) projected onto the weight-one "
                            f"local-Pauli part of transported SQ {role} control directions"
                        ),
                        normalized_by=self.iterative_constant_config.get(
                            "toggling_z_projection_scale",
                            self.config.get("noise", {}).get(
                                "detuning_observation_scale",
                                "detuning_std",
                            ),
                        ),
                        segments=["sq1", "sq2", "sq3", "sq4"],
                        frame_point=self._toggling_z_frame_point(),
                        control_source=self._toggling_projection_control_source(),
                        local_only=True,
                        local_measurement_basis=[
                            name for name, _ in self._pauli_projection_basis()[:6]
                        ],
                        clipped=self._detuning_feature_clipping_enabled(
                            "local_action_toggling_projection"
                        ),
                    )
                )
            if self._include_fixed_kak_action_toggling_projection_observation():
                basis_indices = self._fixed_kak_action_toggling_basis_indices()
                unique_bases = np.unique(basis_indices)
                basis_metadata = {"basis_indices": basis_indices.tolist()}
                if unique_bases.size == 1:
                    basis_metadata["basis_index"] = int(unique_bases[0])
                components.append(
                    self._observation_component(
                        "fixed_kak_action_toggling_projection",
                        self._fixed_kak_action_toggling_projection_observation_dim(),
                        source=(
                            "log(residual_superoperator) projected onto target-specific, "
                            "Walsh-weighted KAK action axes fixed before policy inference"
                        ),
                        normalized_by=self._fixed_kak_action_toggling_projection_scales().tolist(),
                        coefficient_indices=self._fixed_kak_action_toggling_indices().tolist(),
                        minimum_operator_norm=float(
                            self.iterative_constant_config.get(
                                "fixed_kak_action_toggling_min_operator_norm",
                                0.0,
                            )
                        ),
                        **basis_metadata,
                        clipped=self._detuning_feature_clipping_enabled(
                            "fixed_kak_action_toggling_projection"
                        ),
                        detuning_access=False,
                        current_command_dependent=False,
                    )
                )
            if self._include_basis_alpha_detuning_observation():
                components.append(
                    self._observation_component(
                        "basis_alpha_detuning_compensation",
                        self._basis_alpha_detuning_observation_dim(),
                        source=(
                            "known static detuning projected onto the current Walsh-basis "
                            "alpha response after fixed prior bases"
                        ),
                        normalized_by=self._basis_alpha_observation_scale("detuning"),
                        alpha_indices=self._alpha_indices().tolist(),
                    )
                )
            if self._include_basis_alpha_residual_observation():
                components.append(
                    self._observation_component(
                        "basis_alpha_residual_correction",
                        self._basis_alpha_residual_observation_dim(),
                        source=(
                            "residual generator least-squares projected onto the current "
                            "Walsh-basis alpha response after fixed prior bases"
                        ),
                        normalized_by=self._basis_alpha_observation_scale("residual"),
                        alpha_indices=self._alpha_indices().tolist(),
                    )
                )
            if self._include_basis_action_tangent_projection_observation():
                components.append(
                    self._observation_component(
                        "basis_action_tangent_projection",
                        self._basis_action_tangent_projection_observation_dim(),
                        source=(
                            "residual generator independently matched to exact noiseless "
                            "current-basis action tangents after fixed controls"
                        ),
                        normalized_by=self._basis_action_tangent_projection_scales().tolist(),
                        coefficient_indices=self._basis_action_tangent_indices().tolist(),
                        detuning_access=False,
                    )
                )
            if self._include_basis_action_tangent_authority_observation():
                components.append(
                    self._observation_component(
                        "basis_action_tangent_authority",
                        self._basis_action_tangent_authority_observation_dim(),
                        source="normalized norm of each exact noiseless current-basis action tangent",
                        normalized_by=self.iterative_constant_config.get(
                            "basis_action_tangent_authority_scale",
                            self.config.get("noise", {}).get("detuning_std", 1.0),
                        ),
                        coefficient_indices=self._basis_action_tangent_indices().tolist(),
                        detuning_access=False,
                    )
                )
            if self._include_toggling_belief_observation():
                components.append(
                    self._observation_component(
                        "toggling_detuning_belief",
                        self._toggling_belief_observation_dim(),
                        source="least-squares fit against noiseless KAK toggling-frame Z axes",
                        normalized_by=self.iterative_constant_config.get(
                            "detuning_estimate_observation_scale",
                            self.config.get("noise", {}).get("detuning_observation_scale", "detuning_std"),
                        ),
                        segments=self._toggling_z_segments(),
                        frame_point=self._toggling_z_frame_point(),
                    )
                )
            if bool(self.iterative_constant_config.get("include_sensitivity_detuning_observation", False)):
                components.append(
                    self._observation_component(
                        "sensitivity_detuning_estimate",
                        self._sensitivity_detuning_observation_dim(),
                        source="baseline detuning sensitivity least-squares fit",
                        normalized_by=self.iterative_constant_config.get(
                            "detuning_estimate_observation_scale",
                            self.config.get("noise", {}).get("detuning_observation_scale", "detuning_std"),
                        ),
                        projection=self._sensitivity_projection_mode(),
                        includes_diagnostics=bool(
                            self.iterative_constant_config.get("include_sensitivity_fit_diagnostics", False)
                        ),
                    )
                )
            if bool(self.iterative_constant_config.get("include_detuning_belief_observation", False)):
                components.append(
                    self._observation_component(
                        "detuning_belief",
                        self._detuning_belief_observation_dim(),
                        source="baseline detuning sensitivity least-squares fit",
                        normalized_by=self.iterative_constant_config.get(
                            "detuning_estimate_observation_scale",
                            self.config.get("noise", {}).get("detuning_observation_scale", "detuning_std"),
                        ),
                        projection=self._sensitivity_projection_mode(),
                    )
                )
            history_length = self._detuning_estimator_history_length()
            if history_length:
                components.append(
                    self._observation_component(
                        "previous_detuning_estimator_frames",
                        history_length * self._detuning_estimator_base_feature_dim(),
                        history_length=history_length,
                    )
                )
            return components

        components = [self._observation_component("step_index", 1, normalized=True)]
        if self.noise_model.enabled:
            if self.noise_observability == "observed":
                components.append(
                    self._observation_component("noise_vector", 6, source="noise_model.normalized_vector")
                )
            elif self.noise_observability == "observed_without_detuning":
                components.append(
                    self._observation_component(
                        "noise_rates",
                        4,
                        source="noise_model.normalized_rate_vector",
                    )
                )
            elif self.noise_observability == "observed_detuning_std":
                components.append(
                    self._observation_component(
                        "noise_std_vector",
                        6,
                        source="noise_model.normalized_std_vector",
                    )
                )
        components.extend(
            [
                self._observation_component("current_operator", encoded_matrix_dim, encoding="real_imag"),
                self._observation_component("residual_operator", encoded_matrix_dim, encoding="real_imag"),
            ]
        )
        return components

    def reset(self, *, seed=None, options=None):
        options = options or {}
        reference_override = options.get("reference_coefficients")
        if reference_override is None:
            self._reference_coefficients_override = None
        else:
            reference_override = np.asarray(reference_override, dtype=float)
            expected_shape = (self.num_walsh_modes, self.coefficient_dim)
            if reference_override.shape != expected_shape:
                raise ValueError(
                    f"reference_coefficients override must have shape {expected_shape}, "
                    f"got {reference_override.shape}"
                )
            self._reference_coefficients_override = reference_override.copy()
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self._detuning_estimator_history = []
        self._baseline_detuning_sensitivity_cache = {}
        self._toggling_z_basis_cache = {}
        self._fixed_kak_action_toggling_cache = {}
        self._basis_alpha_response_cache = {}
        self._basis_action_tangent_cache = {}
        self._residual_generator_cache = None
        self._deterministic_alpha_physical_command = None
        self.physical_coefficients = np.zeros((self.num_walsh_modes, self.coefficient_dim), dtype=float)
        self.control_error_coefficients = np.zeros_like(self.physical_coefficients)
        self.control_error_multipliers = np.zeros_like(self.physical_coefficients)
        if self._is_iterative_sequential_basis():
            self.accumulated_action = np.zeros((self.num_walsh_modes, self.coefficient_dim), dtype=float)
        else:
            self.accumulated_action = np.zeros(self.coefficient_dim, dtype=float)
        self.target = self._sample_target()
        self._direct_cartan_reference_cache = None
        self._kak_exchange_reference_cache = None
        self.base_physical_coefficients = self._base_coefficients()
        self.iterative_action_scales = self._iterative_action_scales()
        if self._control_error_enabled() and self.control_error_config["mode"] == "systematic":
            self._sample_control_error_multipliers()
        if self._is_iterative_constant():
            self._update_iterative_coefficients()
            if not self._use_iterative_final_command_control_error():
                self.control_error_coefficients = self._control_error_for_physical_command(
                    self.physical_coefficients
                )
        self.noise_sample = self.noise_model.sample(self.rng)
        if self.use_superoperator:
            self.current_operator = qops.unitary_to_superoperator(self.initial)
            self.target_operator = qops.unitary_to_superoperator(self.target)
        else:
            self.current_operator = self.initial.copy()
            self.target_operator = self.target.copy()
        if self._is_iterative_constant():
            self._propagate()
            if self._uses_deterministic_alpha_controller():
                self._apply_deterministic_alpha_controller()
                self._update_iterative_coefficients()
                if not self._use_iterative_final_command_control_error():
                    self.control_error_coefficients = self._control_error_for_physical_command(
                        self.physical_coefficients
                    )
                self._propagate()
        self.fidelity = self._compute_fidelity()
        self.reward = log_infidelity_reward(self.fidelity, self.reward_eps)
        return self._get_observation(), self._get_info()

    def _base_coefficients(self) -> np.ndarray:
        if self.control_model not in {"direct_cartan_15", *KAK_EXCHANGE_MODELS}:
            return np.zeros((self.num_walsh_modes, self.coefficient_dim), dtype=float)

        if self.action_mode == "residual":
            return self._reference_coefficients()
        if self.action_mode != "iterative_constant":
            return np.zeros((self.num_walsh_modes, self.coefficient_dim), dtype=float)

        mode = str(self.iterative_constant_config.get("base_mode", "zero")).strip().lower().replace("-", "_")
        if mode in {"zero", "scratch", "none"}:
            return np.zeros((self.num_walsh_modes, self.coefficient_dim), dtype=float)
        if mode in {"analytic", "analytical", "kak"}:
            return self._reference_coefficients()
        if mode in {
            "analytic_without_alpha",
            "analytical_without_alpha",
            "analytic_nonalpha",
            "residual_nonalpha",
        }:
            coefficients = self._reference_coefficients()
            coefficients[:, self._alpha_indices()] = 0.0
            return coefficients
        raise ValueError(
            "iterative_constant.base_mode must be 'zero', 'analytic', or 'analytic_without_alpha'"
        )

    def _direct_cartan_reference_coefficients(self) -> np.ndarray:
        from ..baselines.two_qubit_kak import direct_cartan_coefficients

        if self._direct_cartan_reference_cache is None:
            self._direct_cartan_reference_cache = direct_cartan_coefficients(
                self.config, target=self.target, initial=self.initial
            )
        return self._direct_cartan_reference_cache.copy()

    def _kak_exchange_reference_coefficients(self) -> np.ndarray:
        from ..baselines.two_qubit_kak import kak_exchange_coefficients

        if self._kak_exchange_reference_cache is None:
            self._kak_exchange_reference_cache = kak_exchange_coefficients(
                self.config, target=self.target, initial=self.initial
            )
        return self._kak_exchange_reference_cache.copy()

    def _reference_coefficients(self) -> np.ndarray:
        if self._reference_coefficients_override is not None:
            return self._reference_coefficients_override.copy()
        if self.control_model in KAK_EXCHANGE_MODELS:
            return self._kak_exchange_reference_coefficients()
        return self._direct_cartan_reference_coefficients()

    def _alpha_indices(self) -> np.ndarray:
        if self.control_model == "kak_exchange_27":
            return np.array([0, 1, 7, 8, 14, 15, 21, 22], dtype=int)
        if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
            return np.array([0, 1, 9, 10, 18, 19, 27, 28], dtype=int)
        return np.array([0, 3, 9, 12], dtype=int)

    def _alpha_tie_groups(self) -> tuple[np.ndarray, np.ndarray]:
        if self.control_model in KAK_EXCHANGE_MODELS:
            return np.array([0, 2, 4, 6], dtype=int), np.array([1, 3, 5, 7], dtype=int)
        return np.array([0, 2], dtype=int), np.array([1, 3], dtype=int)

    def _additional_trainable_indices(self) -> np.ndarray:
        value = self.iterative_constant_config.get(
            "additional_trainable_indices",
            self.iterative_constant_config.get("extra_trainable_indices", []),
        )
        indices = np.array([int(index) for index in value], dtype=int)
        if indices.size == 0:
            return indices
        if indices.ndim != 1:
            raise ValueError("iterative_constant.additional_trainable_indices must be a 1D sequence")
        if np.any(indices < 0) or np.any(indices >= self.coefficient_dim):
            raise ValueError("iterative_constant.additional_trainable_indices contains an out-of-range index")
        if np.unique(indices).size != indices.size:
            raise ValueError("iterative_constant.additional_trainable_indices must not contain duplicates")
        alpha_indices = self._alpha_indices()
        overlap = np.intersect1d(indices, alpha_indices)
        if overlap.size:
            raise ValueError(
                "iterative_constant.additional_trainable_indices must not contain alpha-tied indices "
                f"{overlap.tolist()}"
            )
        return indices.astype(int)

    def _tq_detuning_indices(self) -> np.ndarray:
        if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
            return np.array([7, 8, 16, 17, 25, 26], dtype=int)
        return np.array([], dtype=int)

    def _default_iterative_scale(self) -> float:
        return float(self.config.get("noise", {}).get("detuning_std", self.bounds.alpha_max))

    def _per_basis_values(self, value, name: str) -> np.ndarray:
        values = np.asarray(value, dtype=float)
        if values.ndim == 0:
            return np.full(self.num_walsh_modes, float(values), dtype=float)
        values = values.reshape(-1)
        if values.size != self.num_walsh_modes:
            raise ValueError(
                f"iterative_constant.{name} must be a scalar or have length num_walsh_modes "
                f"({self.num_walsh_modes})"
            )
        return values.astype(float)

    def _iterative_alpha_scales(self) -> np.ndarray:
        if "alpha_scales" in self.iterative_constant_config:
            value = self.iterative_constant_config["alpha_scales"]
        else:
            value = self.iterative_constant_config.get("alpha_scale", self._default_iterative_scale())
        return self._per_basis_values(value, "alpha_scales")

    def _iterative_tq_detuning_alpha_scales(self) -> np.ndarray:
        if (
            self._uses_tied_alpha_tq_detuning_action()
            and bool(self.iterative_constant_config.get("tie_tq_detuning_scale_to_alpha", True))
        ):
            return self._iterative_alpha_scales()
        if "tq_detuning_alpha_scales" in self.iterative_constant_config:
            value = self.iterative_constant_config["tq_detuning_alpha_scales"]
        else:
            value = self.iterative_constant_config.get(
                "tq_detuning_alpha_scale",
                self.config.get("noise", {}).get("detuning_std", self._default_iterative_scale()),
            )
        return self._per_basis_values(value, "tq_detuning_alpha_scales")

    def _iterative_action_scales(self) -> np.ndarray:
        if not self._is_iterative_constant():
            return np.zeros(self.coefficient_dim, dtype=float)
        mode = str(self.iterative_constant_config.get("scale_mode", "uniform")).strip().lower().replace("-", "_")
        if mode in {"uniform", "constant", "same_as_noise"}:
            scale_value = self.iterative_constant_config.get("action_scale", self._default_iterative_scale())
            scale_array = np.asarray(scale_value, dtype=float)
            if self._is_iterative_sequential_basis():
                if scale_array.ndim == 2 and scale_array.shape == (self.num_walsh_modes, self.coefficient_dim):
                    return scale_array.astype(float)
                flat = scale_array.reshape(-1)
                if flat.size == 1:
                    return np.full((self.num_walsh_modes, self.coefficient_dim), float(flat[0]), dtype=float)
                if flat.size == self.num_walsh_modes:
                    return np.repeat(flat[:, None], self.coefficient_dim, axis=1).astype(float)
                if flat.size == self.coefficient_dim:
                    return np.repeat(flat[None, :], self.num_walsh_modes, axis=0).astype(float)
                raise ValueError(
                    "iterative_constant.action_scale must be a scalar, length num_walsh_modes, "
                    "length coefficient_dim, or shape (num_walsh_modes, coefficient_dim)"
                )
            flat = scale_array.reshape(-1)
            if flat.size == 1:
                return np.full(self.coefficient_dim, float(flat[0]), dtype=float)
            if flat.size == self.coefficient_dim:
                return flat.astype(float)
            if scale_array.ndim == 2 and scale_array.shape == (self.num_walsh_modes, self.coefficient_dim):
                return scale_array[0].astype(float)
            raise ValueError(
                "iterative_constant.action_scale must be a scalar or length coefficient_dim "
                "for non-sequential iterative control"
            )
        if mode in {
            "analytic_fraction_alpha_noise",
            "analytical_fraction_alpha_noise",
            "residual_fraction_alpha_noise",
        }:
            fraction = float(self.iterative_constant_config.get("residual_fraction", 0.01))
            if fraction < 0.0:
                raise ValueError("iterative_constant.residual_fraction must be non-negative")
            analytic = self._reference_coefficients()
            scales = np.abs(analytic[0]) * fraction
            min_scale = float(self.iterative_constant_config.get("min_scale", 0.0))
            if min_scale > 0.0:
                scales = np.maximum(scales, min_scale)
            if self._is_iterative_sequential_basis():
                all_scales = np.repeat(scales[None, :], self.num_walsh_modes, axis=0)
                all_scales[:, self._alpha_indices()] = self._iterative_alpha_scales()[:, None]
                tq_indices = self._tq_detuning_indices()
                if tq_indices.size:
                    all_scales[:, tq_indices] = self._iterative_tq_detuning_alpha_scales()[:, None]
                return all_scales.astype(float)
            alpha_scale = float(self._iterative_alpha_scales()[0])
            scales[self._alpha_indices()] = alpha_scale
            tq_indices = self._tq_detuning_indices()
            if tq_indices.size:
                scales[tq_indices] = float(self._iterative_tq_detuning_alpha_scales()[0])
            return scales.astype(float)
        raise ValueError(
            "iterative_constant.scale_mode must be 'uniform' or 'analytic_fraction_alpha_noise'"
        )

    def _update_iterative_coefficients(self) -> None:
        if self._is_iterative_sequential_basis():
            self.physical_coefficients[:] = (
                self.base_physical_coefficients + self.iterative_action_scales * self.accumulated_action
            )
            return
        self.physical_coefficients[0] = (
            self.base_physical_coefficients[0] + self.iterative_action_scales * self.accumulated_action
        )

    def _control_error_enabled(self) -> bool:
        return bool(self.control_error_config.get("enabled", False))

    def _use_iterative_final_command_control_error(self) -> bool:
        return (
            self._is_iterative_constant()
            and self.control_error_config.get("iterative_application") == "final_command"
        )

    def _sample_control_error_multipliers(self) -> None:
        fraction = float(self.control_error_config.get("fraction", 0.0))
        if fraction <= 0.0:
            self.control_error_multipliers = np.zeros_like(self.physical_coefficients)
            return
        self.control_error_multipliers = self.rng.normal(
            0.0,
            fraction,
            size=self.physical_coefficients.shape,
        )

    def _sample_absolute_control_error_coefficients(self) -> None:
        std = float(self.control_error_config.get("std", 0.0))
        if std <= 0.0:
            self.control_error_coefficients = np.zeros_like(self.physical_coefficients)
            return
        self.control_error_coefficients = self.rng.normal(
            0.0,
            std,
            size=self.physical_coefficients.shape,
        )

    def _control_error_for_physical_command(self, command: np.ndarray) -> np.ndarray:
        command = np.asarray(command, dtype=float)
        if not self._control_error_enabled():
            return np.zeros_like(command)
        if self.control_error_config.get("model") == "absolute_coefficient":
            std = float(self.control_error_config.get("std", 0.0))
            return self.rng.normal(0.0, std, size=command.shape)

        if self.control_error_config["mode"] == "systematic":
            multipliers = self.control_error_multipliers
            if multipliers.shape != command.shape:
                if (
                    command.ndim == 1
                    and multipliers.ndim == 2
                    and command.shape == multipliers.shape[1:]
                ):
                    multipliers = multipliers[min(self.current_step, multipliers.shape[0] - 1)]
                else:
                    multipliers = np.broadcast_to(multipliers, command.shape)
            return command * multipliers

        fraction = float(self.control_error_config.get("fraction", 0.0))
        return self.rng.normal(0.0, fraction * np.abs(command), size=command.shape)

    def _control_error_for_iterative_action(
        self,
        action: np.ndarray,
        basis_index: int | None,
    ) -> np.ndarray:
        action = np.asarray(action, dtype=float)
        if not self._control_error_enabled():
            return np.zeros_like(action)

        if self._is_iterative_sequential_basis():
            if basis_index is None:
                raise ValueError("basis_index is required for sequential iterative control")
            scales = self.iterative_action_scales[basis_index, self.iterative_trainable_indices]
            multiplier = self.control_error_multipliers[basis_index, self.iterative_trainable_indices]
        else:
            scales = self.iterative_action_scales[self.iterative_trainable_indices]
            multiplier = self.control_error_multipliers[0, self.iterative_trainable_indices]

        nominal_increment = scales * action
        if self.control_error_config.get("model") == "absolute_coefficient":
            std = float(self.control_error_config.get("std", 0.0))
            return self.rng.normal(0.0, std, size=action.shape)

        if self.control_error_config["mode"] == "systematic":
            return nominal_increment * multiplier

        fraction = float(self.control_error_config.get("fraction", 0.0))
        return self.rng.normal(0.0, fraction * np.abs(nominal_increment), size=action.shape)

    def _prepare_control_error_for_propagation(self) -> None:
        if not self._control_error_enabled():
            self.control_error_coefficients = np.zeros_like(self.physical_coefficients)
            return
        if self._use_iterative_final_command_control_error():
            self.control_error_coefficients = self._control_error_for_physical_command(
                self.physical_coefficients
            )

    def _effective_physical_coefficients(self) -> np.ndarray:
        return self.physical_coefficients + self.control_error_coefficients

    def _active_basis_and_coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        coefficients = self._effective_physical_coefficients()
        if self._is_iterative_constant():
            if self._is_iterative_sequential_basis():
                active_modes = min(self._current_iterative_basis_index() + 1, self.num_walsh_modes)
                return self.basis[:active_modes], coefficients[:active_modes]
            return self.basis[:1], coefficients[:1]
        return self.basis[: self.current_step], coefficients[: self.current_step]

    def _build_hamiltonian_bins(self) -> list[np.ndarray]:
        if self.control_model == "direct_cartan_15":
            return [
                *self._build_direct_cartan_hamiltonian_bins("right"),
                *self._build_direct_cartan_hamiltonian_bins("entangler"),
                *self._build_direct_cartan_hamiltonian_bins("left"),
            ]
        if self.control_model in KAK_EXCHANGE_MODELS:
            return [
                hamiltonian
                for segment in self._kak_exchange_segment_sequence()
                for hamiltonian in self._build_kak_exchange_hamiltonian_bins(segment)
            ]
        return self._build_legacy_hamiltonian_bins()

    def _build_legacy_hamiltonian_bins(self) -> list[np.ndarray]:
        hamiltonians = []
        active_basis, active_coefficients = self._active_basis_and_coefficients()
        for bin_index in range(self.num_time_bins):
            hamiltonian = np.zeros((4, 4), dtype=np.complex128)
            for coeff, basis_row in zip(active_coefficients, active_basis):
                hamiltonian += basis_row[bin_index] * two_qubit_hamiltonian(*coeff)
            if self.noise_model.enabled:
                hamiltonian += self.noise_sample.detuning[0] * qops.Z1
                hamiltonian += self.noise_sample.detuning[1] * qops.Z2
            hamiltonians.append(hamiltonian)
        return hamiltonians

    def _build_direct_cartan_hamiltonian_bins(self, segment: str) -> list[np.ndarray]:
        hamiltonians = []
        active_basis, active_coefficients = self._active_basis_and_coefficients()
        for bin_index in range(self.num_time_bins):
            hamiltonian = np.zeros((4, 4), dtype=np.complex128)
            for coeff, basis_row in zip(active_coefficients, active_basis):
                if segment == "right":
                    hamiltonian += basis_row[bin_index] * two_qubit_local_hamiltonian(*coeff[0:6])
                elif segment == "entangler":
                    hamiltonian += basis_row[bin_index] * direct_cartan_entangler_hamiltonian(*coeff[6:9])
                elif segment == "left":
                    hamiltonian += basis_row[bin_index] * two_qubit_local_hamiltonian(*coeff[9:15])
                else:
                    raise ValueError("segment must be 'right', 'entangler', or 'left'")
            if self.noise_model.enabled and segment in self.direct_cartan_detuning_segments:
                hamiltonian += self.noise_sample.detuning[0] * qops.Z1
                hamiltonian += self.noise_sample.detuning[1] * qops.Z2
            hamiltonians.append(hamiltonian)
        return hamiltonians

    @staticmethod
    def _kak_exchange_segment_sequence() -> tuple[str, ...]:
        return ("sq1", "tq1", "sq2", "tq2", "sq3", "tq3", "sq4")

    def _kak_exchange_sq_offset(self, segment: str) -> int:
        if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
            offsets = {"sq1": 0, "sq2": 9, "sq3": 18, "sq4": 27}
        else:
            offsets = {"sq1": 0, "sq2": 7, "sq3": 14, "sq4": 21}
        if segment not in offsets:
            raise ValueError("single-qubit segment must be 'sq1', 'sq2', 'sq3', or 'sq4'")
        return offsets[segment]

    def _kak_exchange_tq_index(self, segment: str) -> int:
        if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
            indices = {"tq1": 6, "tq2": 15, "tq3": 24}
        else:
            indices = {"tq1": 6, "tq2": 13, "tq3": 20}
        if segment not in indices:
            raise ValueError("two-qubit segment must be 'tq1', 'tq2', or 'tq3'")
        return indices[segment]

    def _kak_exchange_tq_detuning_indices(self, segment: str) -> tuple[int, int] | None:
        if self.control_model not in KAK_EXCHANGE_DETUNING_MODELS:
            return None
        indices = {"tq1": (7, 8), "tq2": (16, 17), "tq3": (25, 26)}
        if segment not in indices:
            raise ValueError("two-qubit segment must be 'tq1', 'tq2', or 'tq3'")
        return indices[segment]

    def _kak_exchange_local_hamiltonian(self, coeff: np.ndarray, segment: str) -> np.ndarray:
        offset = self._kak_exchange_sq_offset(segment)
        return two_qubit_local_hamiltonian(
            coeff[offset],
            coeff[offset + 2],
            coeff[offset + 4],
            coeff[offset + 1],
            coeff[offset + 3],
            coeff[offset + 5],
        )

    def _build_kak_exchange_hamiltonian_bins(self, segment: str) -> list[np.ndarray]:
        hamiltonians = []
        active_basis, active_coefficients = self._active_basis_and_coefficients()
        for bin_index in range(self.num_time_bins):
            hamiltonian = np.zeros((4, 4), dtype=np.complex128)
            for coeff, basis_row in zip(active_coefficients, active_basis):
                if segment.startswith("sq"):
                    hamiltonian += basis_row[bin_index] * self._kak_exchange_local_hamiltonian(coeff, segment)
                elif segment.startswith("tq"):
                    hamiltonian += (
                        basis_row[bin_index]
                        * coeff[self._kak_exchange_tq_index(segment)]
                        * qops.EXCHANGE_XX_YY
                    )
                    detuning_indices = self._kak_exchange_tq_detuning_indices(segment)
                    if detuning_indices is not None:
                        hamiltonian += basis_row[bin_index] * (
                            coeff[detuning_indices[0]] * qops.Z1
                            + coeff[detuning_indices[1]] * qops.Z2
                        )
                else:
                    raise ValueError("segment must be one of sq1, tq1, sq2, tq2, sq3, tq3, sq4")
            if self.noise_model.enabled and segment in self.kak_exchange_detuning_segments:
                hamiltonian += self.noise_sample.detuning[0] * qops.Z1
                hamiltonian += self.noise_sample.detuning[1] * qops.Z2
            hamiltonians.append(hamiltonian)
        return hamiltonians

    def _propagate(self):
        self._residual_generator_cache = None
        self._prepare_control_error_for_propagation()
        if self.control_model == "direct_cartan_15":
            self._propagate_direct_cartan()
            return
        if self.control_model in KAK_EXCHANGE_MODELS:
            self._propagate_kak_exchange()
            return
        hamiltonians = self._build_hamiltonian_bins()
        if self.use_superoperator:
            self.current_operator = qops.propagate_superoperator(
                hamiltonians,
                self.final_time,
                two_qubit_jump_ops(self.noise_sample),
            ) @ qops.unitary_to_superoperator(self.initial)
        else:
            self.current_operator = qops.propagate_unitary(hamiltonians, self.final_time) @ self.initial

    def _propagate_direct_cartan(self) -> None:
        right_hamiltonians = self._build_direct_cartan_hamiltonian_bins("right")
        entangler_hamiltonians = self._build_direct_cartan_hamiltonian_bins("entangler")
        left_hamiltonians = self._build_direct_cartan_hamiltonian_bins("left")
        if self.use_superoperator:
            jump_ops = two_qubit_jump_ops(self.noise_sample)
            right = qops.propagate_superoperator(right_hamiltonians, self.segment_time, jump_ops)
            entangler = qops.propagate_superoperator(entangler_hamiltonians, self.segment_time, jump_ops)
            left = qops.propagate_superoperator(left_hamiltonians, self.segment_time, jump_ops)
            self.current_operator = left @ entangler @ right @ qops.unitary_to_superoperator(self.initial)
        else:
            right = qops.propagate_unitary(right_hamiltonians, self.segment_time)
            entangler = qops.propagate_unitary(entangler_hamiltonians, self.segment_time)
            left = qops.propagate_unitary(left_hamiltonians, self.segment_time)
            self.current_operator = left @ entangler @ right @ self.initial

    def _propagate_kak_exchange(self) -> None:
        if self.use_superoperator:
            jump_ops = two_qubit_jump_ops(self.noise_sample)
            current = qops.unitary_to_superoperator(self.initial)
            for segment in self._kak_exchange_segment_sequence():
                segment_operator = qops.propagate_superoperator(
                    self._build_kak_exchange_hamiltonian_bins(segment),
                    self.segment_time,
                    jump_ops,
                )
                current = segment_operator @ current
            self.current_operator = current
            return

        current = self.initial.copy()
        for segment in self._kak_exchange_segment_sequence():
            segment_operator = qops.propagate_unitary(
                self._build_kak_exchange_hamiltonian_bins(segment),
                self.segment_time,
            )
            current = segment_operator @ current
        self.current_operator = current

    def _compute_fidelity(self) -> float:
        if self.use_superoperator:
            return qops.process_trace_fidelity(self.target_operator, self.current_operator)
        return qops.unitary_fidelity(self.target_operator, self.current_operator)

    def _residual_operator(self) -> np.ndarray:
        return self.target_operator @ self.current_operator.conj().T

    def _get_observation(self) -> np.ndarray:
        if self.observation_mode == "paper_static_unitary_38":
            parts = []
            if self.paper_include_step_index:
                parts.append(np.array([self.current_step / self._episode_horizon()], dtype=np.float64))
            relative_unitary = self.target @ self.initial.conj().T
            parts.extend(
                [
                    self.noise_model.normalized_vector(self.noise_sample),
                    qops.encode_complex_matrix_magnitude_phase(relative_unitary),
                ]
            )
            return np.concatenate(parts).astype(np.float32)

        if self.observation_mode in {
            "iterative_operator_accumulated_action",
            "iterative_operator_accumulated_action_magphase",
        }:
            encoder = qops.encode_complex_matrix
            if self.observation_mode == "iterative_operator_accumulated_action_magphase":
                encoder = qops.encode_complex_matrix_magnitude_phase
            parts = self._iterative_extra_observation()
            parts.extend(
                [
                    encoder(self.current_operator),
                    encoder(self._residual_operator()),
                    self._observed_accumulated_action(),
                ]
            )
            return np.concatenate(parts).astype(np.float32)

        if self.observation_mode == "iterative_control_features":
            parts = self._iterative_extra_observation()
            parts.append(self._observed_accumulated_action())
            return np.concatenate(parts).astype(np.float32)

        if self.observation_mode == "iterative_detuning_estimator_features":
            return self._detuning_estimator_observation()

        parts = [np.array([self.current_step / self._episode_horizon()], dtype=np.float64)]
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
            average_gate_fidelity = qops.average_gate_fidelity_from_process_trace(self.fidelity, 4)
        else:
            average_gate_fidelity = qops.average_gate_fidelity_from_unitary_fidelity(self.fidelity, 4)
        return {
            "fidelity": self.fidelity,
            "average_gate_fidelity": average_gate_fidelity,
            "reward": self.reward,
            "current_step": self.current_step,
            "current_basis_index": self._current_iterative_basis_index() if self._is_iterative_constant() else None,
            "current_basis_step": self._current_iterative_basis_step() if self._is_iterative_constant() else None,
            "iterative_basis_mode": self.iterative_basis_mode if self._is_iterative_constant() else None,
            "iterative_steps_per_basis": (
                self.iterative_steps_per_basis.tolist() if self._is_iterative_constant() else None
            ),
            "noise_params": self.noise_sample.as_vector(),
            "physical_coefficients": self.physical_coefficients.copy(),
            "control_error_coefficients": self.control_error_coefficients.copy(),
            "effective_physical_coefficients": self._effective_physical_coefficients().copy(),
            "control_error_mode": self.control_error_config["mode"] if self._control_error_enabled() else None,
            "control_error_model": self.control_error_config["model"] if self._control_error_enabled() else None,
            "control_error_fraction": float(self.control_error_config.get("fraction", 0.0)),
            "control_error_std": float(self.control_error_config.get("std", 0.0)),
            "control_error_iterative_application": (
                self.control_error_config.get("iterative_application")
                if self._control_error_enabled()
                else None
            ),
            "base_physical_coefficients": self.base_physical_coefficients.copy(),
            "accumulated_action": self.accumulated_action.copy(),
            "iterative_action_scales": self.iterative_action_scales.copy(),
            "deterministic_alpha_controller": (
                self._deterministic_alpha_controller_mode() if self._is_iterative_constant() else None
            ),
            "deterministic_alpha_physical_command": (
                None
                if getattr(self, "_deterministic_alpha_physical_command", None) is None
                else self._deterministic_alpha_physical_command.copy()
            ),
            "initial_unitary": self.initial.copy(),
            "target_unitary": self.target.copy(),
        }

    def step(self, action):
        if self.current_step >= self._episode_horizon():
            raise RuntimeError("episode is already complete; call reset before step")
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if action.shape != (self.action_dim,):
            raise ValueError(f"action must have shape {(self.action_dim,)}, got {action.shape}")
        previous_detuning_estimator_feature = (
            self._detuning_estimator_base_features()
            if self._uses_detuning_estimator_observation()
            else None
        )
        if self._is_iterative_constant():
            expanded_action = self._expand_iterative_action(action)
            if self._is_iterative_sequential_basis():
                basis_index = self._current_iterative_basis_index()
                self.accumulated_action[basis_index, self.iterative_trainable_indices] += expanded_action
                if not self._use_iterative_final_command_control_error():
                    self.control_error_coefficients[basis_index, self.iterative_trainable_indices] += (
                        self._control_error_for_iterative_action(expanded_action, basis_index)
                    )
            else:
                self.accumulated_action[self.iterative_trainable_indices] += expanded_action
                if not self._use_iterative_final_command_control_error():
                    self.control_error_coefficients[0, self.iterative_trainable_indices] += (
                        self._control_error_for_iterative_action(expanded_action, None)
                    )
            if bool(self.iterative_constant_config.get("clip_accumulated_action", False)):
                limit = float(self.iterative_constant_config.get("accumulated_action_limit", 1.0))
                self.accumulated_action = np.clip(self.accumulated_action, -limit, limit)
            if (
                self._uses_deterministic_alpha_controller()
                and self._deterministic_alpha_controller_update_mode() == "step"
            ):
                self._apply_deterministic_alpha_controller()
            self._update_iterative_coefficients()
        elif self.control_model in {"direct_cartan_15", *KAK_EXCHANGE_MODELS}:
            if self.action_mode == "residual":
                if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
                    scaled_action = scale_kak_exchange_detuning_residual_action(action, self.bounds)
                elif self.control_model == "kak_exchange_27":
                    scaled_action = scale_kak_exchange_residual_action(action, self.bounds)
                else:
                    scaled_action = scale_direct_cartan_residual_action(action, self.bounds)
                self.physical_coefficients[self.current_step] = (
                    self.base_physical_coefficients[self.current_step] + scaled_action
                )
            else:
                if self.control_model in KAK_EXCHANGE_DETUNING_MODELS:
                    self.physical_coefficients[self.current_step] = scale_kak_exchange_detuning_action(
                        action,
                        self.bounds,
                    )
                elif self.control_model == "kak_exchange_27":
                    self.physical_coefficients[self.current_step] = scale_kak_exchange_action(action, self.bounds)
                else:
                    self.physical_coefficients[self.current_step] = scale_direct_cartan_action(action, self.bounds)
            self.control_error_coefficients[self.current_step] = (
                self._control_error_for_physical_command(self.physical_coefficients)[self.current_step]
            )
        else:
            self.physical_coefficients[self.current_step] = scale_two_qubit_action(action, self.bounds)
            self.control_error_coefficients[self.current_step] = (
                self._control_error_for_physical_command(self.physical_coefficients)[self.current_step]
            )
        self.current_step += 1
        self._propagate()
        self.fidelity = self._compute_fidelity()
        self.reward = log_infidelity_reward(self.fidelity, self.reward_eps)
        if previous_detuning_estimator_feature is not None:
            self._push_detuning_estimator_history(previous_detuning_estimator_feature)
        target_reached = self.fidelity >= self.terminate_fidelity
        horizon_exhausted = self.current_step >= self._episode_horizon()
        terminated = target_reached or (horizon_exhausted and self.horizon_end == "terminated")
        truncated = horizon_exhausted and not target_reached and self.horizon_end == "truncated"
        return self._get_observation(), self.reward, terminated, truncated, self._get_info()

    def evaluate_physical_coefficients(self, coefficients: np.ndarray) -> dict:
        coefficients = np.asarray(coefficients, dtype=float)
        expected_shape = (self.num_walsh_modes, self.coefficient_dim)
        if coefficients.shape != expected_shape:
            raise ValueError(f"expected coefficients shape {expected_shape}, got {coefficients.shape}")
        self.physical_coefficients = coefficients.copy()
        if self._use_iterative_final_command_control_error():
            self.control_error_coefficients = np.zeros_like(self.physical_coefficients)
        else:
            self.control_error_coefficients = self._control_error_for_physical_command(
                self.physical_coefficients
            )
        self.current_step = self._episode_horizon()
        self._propagate()
        self.fidelity = self._compute_fidelity()
        self.reward = log_infidelity_reward(self.fidelity, self.reward_eps)
        return self._get_info()

    def pulse_hamiltonian_bins(self) -> list[np.ndarray]:
        return self._build_hamiltonian_bins()

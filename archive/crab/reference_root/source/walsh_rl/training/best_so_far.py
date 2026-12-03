"""Best-so-far pulse-calibration agents with fixed prior stages."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from .. import quantum_ops as qops
from .._compat import EnvBase, spaces
from ..config import dump_config, load_config
from .logging import append_metric_row, save_json
from .sb3 import (
    _evaluation_seeds,
    _flatten_observation_metadata,
    _load_sb3_stack,
    _make_checkpoint_reference_cache,
    _model_kwargs,
    make_env,
    normalize_training_config,
)
from .two_stage_td3 import _reset_iterative_episode_state


ALPHA_INDICES_27 = [0, 1, 7, 8, 14, 15, 21, 22]
GAMMA_INDICES_27 = [2, 3, 9, 10, 16, 17, 23, 24]
PHI_INDICES_27 = [4, 5, 11, 12, 18, 19, 25, 26]
EXCHANGE_INDICES_27 = [6, 13, 20]
GROUP_INDICES = {
    "alpha": ALPHA_INDICES_27,
    "gamma": GAMMA_INDICES_27,
    "phi": PHI_INDICES_27,
    "exchange": EXCHANGE_INDICES_27,
}
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _full_kak_observation_scales_27() -> list[float]:
    scales = np.full(27, 1.0e8, dtype=float)
    scales[PHI_INDICES_27] = np.pi
    return scales.tolist()


def _load_model(path: str | Path, algorithm: str):
    key = (str(algorithm).lower(), str(path))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    algorithms, _, _ = _load_sb3_stack()
    if key[0] not in algorithms:
        raise ValueError(f"unsupported saved-policy algorithm {algorithm!r}")
    model = algorithms[key[0]].load(str(path), device="auto")
    _MODEL_CACHE[key] = model
    return model


def _adapt_observation(observation: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(observation, dtype=np.float32)
    if tuple(values.shape) == shape:
        return values
    flat = values.reshape(-1)
    result = np.zeros(int(np.prod(shape)), dtype=np.float32)
    copy_size = min(flat.size, result.size)
    result[:copy_size] = flat[:copy_size]
    return result.reshape(shape)


def _task_snapshot(env) -> SimpleNamespace:
    noise = env.noise_sample
    return SimpleNamespace(
        target=env.target.copy(),
        target_operator=env.target_operator.copy(),
        noise_sample=SimpleNamespace(
            detuning=noise.detuning.copy(),
            relaxation_rates=noise.relaxation_rates.copy(),
            dephasing_rates=noise.dephasing_rates.copy(),
        ),
        base_physical_coefficients=env.base_physical_coefficients.copy(),
        reference_coefficients=env._reference_coefficients().copy(),
    )


def _unique_indices(stages: list[dict[str, Any]]) -> list[int]:
    result: list[int] = []
    for stage in stages:
        for index in stage["train_indices"]:
            value = int(index)
            if value not in result:
                result.append(value)
    return result


def _expanded_raw_stages(settings: dict) -> list[dict[str, Any]]:
    templates = settings.get("stages", [])
    iterations = int(settings.get("iterations", 1))
    if iterations <= 0:
        raise ValueError("best_so_far_agent.iterations must be positive")
    if iterations == 1:
        result = [copy.deepcopy(stage) for stage in templates]
    else:
        result = []
        for iteration in range(1, iterations + 1):
            for template in templates:
                stage = copy.deepcopy(template)
                template_name = str(stage["name"])
                stage["template_name"] = template_name
                stage["iteration"] = iteration
                stage["name"] = f"iter{iteration:02d}_{template_name}"
                result.append(stage)
    for index, stage in enumerate(result):
        stage["chain_stage_index"] = index
        stage["chain_stage_count"] = len(result)
    return result


def _stage_marker(env, basis_index: int) -> int:
    return int(np.sum(env.iterative_steps_per_basis[:basis_index]))


class BestSoFarStageEnv(EnvBase):
    """Probe candidate commands while retaining only the best pulse seen."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_config: dict,
        stage: dict[str, Any],
        prior_stages: list[dict[str, Any]],
        *,
        command_cache: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        self.env_config = copy.deepcopy(env_config)
        self.env = make_env(self.env_config)
        self.stage = copy.deepcopy(stage)
        self.prior_stages = copy.deepcopy(prior_stages)
        self.stage_name = str(stage["name"])
        self.group = str(stage["group"])
        self.basis_index = int(stage["basis_index"])
        self.train_indices = np.asarray(stage["train_indices"], dtype=int)
        self.probe_steps = int(stage["probe_steps"])
        self.command_limit = self._per_action_values(stage["command_limit"], "command_limit")
        self.initial_radius = self._per_action_values(stage["initial_radius"], "initial_radius")
        self.final_radius = self._per_action_values(stage["final_radius"], "final_radius")
        if np.any(self.command_limit <= 0.0):
            raise ValueError("best-so-far command limits must be positive")
        if np.any(self.initial_radius <= 0.0) or np.any(self.final_radius <= 0.0):
            raise ValueError("best-so-far proposal radii must be positive")
        self._command_cache = {} if command_cache is None else command_cache
        self._episode_source = None
        self._probe_step = 0
        self.best_residual = np.zeros_like(self.env.base_physical_coefficients)
        self._best_base_observation = None
        self._best_operator = None
        self._best_fidelity = 0.0
        self._best_average_gate_fidelity = 0.0
        self._best_absolute_reward = 0.0
        self._last_probe_observation = None
        self._last_probe_command = np.zeros(self.train_indices.size, dtype=float)
        self._last_probe_average_gate_fidelity = 0.0
        self._last_accepted = False
        self.observation_method = str(stage.get("gamma_phi_observation_method", "combined"))
        self._fixed_projection_observation = self.observation_method == "fixed_kak_toggling"
        self._include_full_probe_delta = self.observation_method in {
            "combined",
            "fixed_kak_toggling",
        }
        self._best_method_frame = np.array([], dtype=np.float32)
        self._last_method_delta = np.array([], dtype=np.float32)
        self._last_probe_action = np.zeros(self.train_indices.size, dtype=np.float32)

        base_low = np.asarray(self.env.observation_space.low, dtype=np.float32).reshape(-1)
        base_high = np.asarray(self.env.observation_space.high, dtype=np.float32).reshape(-1)
        self._probe_delta_indices = (
            self._fixed_probe_delta_indices()
            if self._fixed_projection_observation
            else np.arange(base_low.size, dtype=int)
        )
        if self._include_full_probe_delta:
            delta_low = base_low[self._probe_delta_indices] - base_high[self._probe_delta_indices]
            delta_high = base_high[self._probe_delta_indices] - base_low[self._probe_delta_indices]
        else:
            delta_low = np.array([], dtype=np.float32)
            delta_high = np.array([], dtype=np.float32)
        action_low = -np.ones(2 * self.train_indices.size, dtype=np.float32)
        action_high = np.ones(2 * self.train_indices.size, dtype=np.float32)
        context_dim = 4 if self._fixed_projection_observation else 28
        context_low = -np.ones(context_dim, dtype=np.float32)
        context_high = np.ones(context_dim, dtype=np.float32)
        method_dim = self._method_observation_dim()
        method_low = -np.ones(method_dim, dtype=np.float32)
        method_high = np.ones(method_dim, dtype=np.float32)
        scalar_dim = 3 if self._fixed_projection_observation else 5
        scalar_low = np.zeros(scalar_dim, dtype=np.float32)
        scalar_high = np.ones(scalar_dim, dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.concatenate(
                [base_low, delta_low, action_low, context_low, method_low, scalar_low]
            ),
            high=np.concatenate(
                [base_high, delta_high, action_high, context_high, method_high, scalar_high]
            ),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.train_indices.size,),
            dtype=np.float32,
        )

    def _fixed_probe_delta_indices(self) -> np.ndarray:
        dynamic_names = {
            "full_pauli_residual_projection",
            "local_pauli_residual_projection",
            "local_z_residual_projection",
            "log_infidelity",
            "toggling_z_segments_projection",
            "toggling_z_sum_projection",
            "local_toggling_z_segments_projection",
            "local_toggling_z_sum_projection",
            "local_toggling_gamma_segments_projection",
            "local_toggling_phi_segments_projection",
            "fixed_kak_action_toggling_projection",
        }
        result = []
        offset = 0
        for component in self.env.observation_metadata()["components"]:
            dimension = int(component["dim"])
            if component["name"] in dynamic_names:
                result.extend(range(offset, offset + dimension))
            offset += dimension
        return np.asarray(result, dtype=int)

    def _per_action_values(self, value, name: str) -> np.ndarray:
        values = np.asarray(value, dtype=float)
        if values.ndim == 0:
            return np.full(self.train_indices.size, float(values), dtype=float)
        values = values.reshape(-1)
        if values.size != self.train_indices.size:
            raise ValueError(f"stage {name} must be scalar or have length {self.train_indices.size}")
        return values.astype(float)

    def reset(self, *, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self._episode_source = _task_snapshot(self.env)
        self._command_cache.clear()
        return self._initialize_episode()

    def reset_from_source(self, source_env):
        self.env.reset(seed=0)
        source = getattr(source_env, "_episode_source", None) or source_env
        base_rows = source.base_physical_coefficients[: self.env.num_walsh_modes]
        _reset_iterative_episode_state(self.env, source, base_coefficients=base_rows)
        self._episode_source = _task_snapshot(self.env)
        return self._initialize_episode()

    def reset_from_source_and_residual(self, source_env, residual: np.ndarray):
        """Reset one frozen policy at an externally retained command.

        This is evaluation-only plumbing for repeated calibration cycles. It
        deliberately bypasses seed and prior-policy replay because those
        controls are already represented by ``residual``.
        """

        self.env.reset(seed=0)
        source = getattr(source_env, "_episode_source", None) or source_env
        base_rows = source.base_physical_coefficients[: self.env.num_walsh_modes]
        _reset_iterative_episode_state(self.env, source, base_coefficients=base_rows)
        self._episode_source = _task_snapshot(self.env)
        self._command_cache.clear()
        initial = np.zeros_like(self.env.base_physical_coefficients)
        supplied = np.asarray(residual, dtype=float)
        if supplied.ndim != 2 or supplied.shape[1] != initial.shape[1]:
            raise ValueError(
                "initial calibration residual must have shape (K, coefficient_dim)"
            )
        rows = min(initial.shape[0], supplied.shape[0])
        initial[:rows] = supplied[:rows]
        return self._initialize_episode(initial_residual=initial)

    def _initialize_episode(self, initial_residual: np.ndarray | None = None):
        residual = np.zeros_like(self.env.base_physical_coefficients)
        if initial_residual is not None:
            residual[:] = np.asarray(initial_residual, dtype=float)
        else:
            residual = self._replay_initial_controls(residual)

        current = residual[self.basis_index, self.train_indices]
        residual[self.basis_index, self.train_indices] = np.clip(
            current,
            -self.command_limit,
            self.command_limit,
        )
        self._probe_step = 0
        self.best_residual = residual
        self._evaluate_and_store_best(residual)
        self._last_probe_observation = self._best_base_observation.copy()
        self._last_probe_command = self.best_residual[self.basis_index, self.train_indices].copy()
        self._last_probe_average_gate_fidelity = self._best_average_gate_fidelity
        self._last_accepted = False
        self._last_method_delta = np.zeros_like(self._best_method_frame)
        self._last_probe_action = np.zeros(self.train_indices.size, dtype=np.float32)
        info = self._best_info(probe_agf=self._best_average_gate_fidelity, accepted=False, reward=0.0)
        return self._compose_observation(np.zeros_like(self._best_base_observation)), info

    def _replay_initial_controls(self, residual: np.ndarray) -> np.ndarray:
        global_seed_policy = self.stage.get("global_seed_policy")
        if global_seed_policy:
            seed_residual = self._rollout_seed_policy(global_seed_policy)
            rows = min(residual.shape[0], seed_residual.shape[0])
            residual[:rows] = seed_residual[:rows]
        deterministic_rule = self.stage.get("deterministic_detuning_rule")
        if deterministic_rule:
            rule_residual = self._deterministic_detuning_residual(deterministic_rule)
            rule_basis = int(deterministic_rule.get("basis_index", self.basis_index))
            residual[rule_basis, self.train_indices] = rule_residual
        seed_policy = self.stage.get("seed_policy")
        if seed_policy:
            seed_residual = self._rollout_seed_policy(seed_policy)
            seed_basis = int(seed_policy.get("basis_index", self.basis_index))
            residual[seed_basis, self.train_indices] = seed_residual[seed_basis, self.train_indices]
        for prior_index, prior in enumerate(self.prior_stages):
            prior_residual = self._rollout_prior_stage(
                prior,
                self.prior_stages[:prior_index],
            )
            prior_basis = int(prior["stage"]["basis_index"])
            prior_indices = np.asarray(prior["stage"]["train_indices"], dtype=int)
            residual[prior_basis, prior_indices] = prior_residual[prior_basis, prior_indices]

        return residual

    def _deterministic_detuning_residual(self, rule: dict[str, Any]) -> np.ndarray:
        slopes = self._per_action_values(rule.get("slopes", -1.0), "deterministic rule slopes")
        intercepts = self._per_action_values(
            rule.get("intercepts", 0.0),
            "deterministic rule intercepts",
        )
        qubits = np.asarray(rule.get("qubits", [0, 1, 0, 1, 0, 1, 0, 1]), dtype=int).reshape(-1)
        if qubits.size != self.train_indices.size:
            raise ValueError(
                "deterministic rule qubits must have length "
                f"{self.train_indices.size}, got {qubits.size}"
            )
        if np.any((qubits < 0) | (qubits >= self.env.noise_sample.detuning.size)):
            raise ValueError("deterministic rule qubit indices are outside the detuning vector")
        return intercepts + slopes * self.env.noise_sample.detuning[qubits]

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).reshape(-1)
        if action.shape != (self.train_indices.size,):
            raise ValueError(f"probe action must have shape {(self.train_indices.size,)}, got {action.shape}")
        if self._probe_step >= self.probe_steps:
            raise RuntimeError("best-so-far episode is complete; call reset")

        previous_best_observation = self._best_base_observation.copy()
        previous_best_method_frame = self._best_method_frame.copy()
        previous_best_agf = self._best_average_gate_fidelity
        previous_potential = self._potential(previous_best_agf)
        radius = self._proposal_radius()
        best_command = self.best_residual[self.basis_index, self.train_indices]
        proposal_command = np.clip(
            best_command + radius * action,
            -self.command_limit,
            self.command_limit,
        )
        proposal_residual = self.best_residual.copy()
        proposal_residual[self.basis_index, self.train_indices] = proposal_command
        probe_observation, probe_info = self._evaluate_residual(
            proposal_residual,
            projection_reference_residual=self.best_residual,
        )
        probe_method_frame = self._method_feature_frame(probe_info)
        probe_agf = float(probe_info["average_gate_fidelity"])
        accepted = probe_agf > previous_best_agf + float(self.stage.get("acceptance_tolerance", 0.0))

        if accepted:
            self.best_residual = proposal_residual
            self._best_operator = self.env.current_operator.copy()
            self._best_fidelity = float(self.env.fidelity)
            self._best_average_gate_fidelity = probe_agf
            self._best_absolute_reward = float(self.env.reward)
            self._best_method_frame = probe_method_frame.copy()
            self._best_base_observation = self._observation_for_current_operator(
                self.best_residual
            )
        else:
            self._restore_best_state()

        self._probe_step += 1
        self._last_probe_observation = probe_observation.copy()
        self._last_probe_command = proposal_command.copy()
        self._last_probe_average_gate_fidelity = probe_agf
        self._last_accepted = bool(accepted)
        self._last_method_delta = probe_method_frame - previous_best_method_frame
        self._last_probe_action = action.copy()
        reward = max(0.0, self._potential(self._best_average_gate_fidelity) - previous_potential)
        delta = probe_observation - previous_best_observation
        terminated = False
        truncated = self._probe_step >= self.probe_steps
        info = self._best_info(probe_agf=probe_agf, accepted=accepted, reward=reward, radius=radius)
        return self._compose_observation(delta), float(reward), terminated, truncated, info

    def _potential(self, average_gate_fidelity: float) -> float:
        eps = float(self.env_config.get("reward_eps", 1.0e-8))
        return float(-np.log10(max(eps, 1.0 - np.clip(average_gate_fidelity, 0.0, 1.0))))

    def _proposal_radius(self) -> np.ndarray:
        if self.probe_steps <= 1:
            return self.final_radius.copy()
        fraction = self._probe_step / (self.probe_steps - 1)
        return self.initial_radius * np.power(self.final_radius / self.initial_radius, fraction)

    def _evaluate_and_store_best(self, residual: np.ndarray) -> None:
        observation, info = self._evaluate_residual(
            residual,
            projection_reference_residual=residual,
        )
        self._best_base_observation = observation.copy()
        self._best_operator = self.env.current_operator.copy()
        self._best_fidelity = float(info["fidelity"])
        self._best_average_gate_fidelity = float(info["average_gate_fidelity"])
        self._best_absolute_reward = float(self.env.reward)
        self._best_method_frame = self._method_feature_frame(info)

    def _uses_adaptive_toggling_reference(self) -> bool:
        return (
            str(
                self.env.iterative_constant_config.get(
                    "toggling_projection_control_source",
                    "base",
                )
            ).strip().lower().replace("-", "_")
            in {"current", "command", "current_command", "current_pulse"}
        )

    def _set_toggling_projection_reference(self, residual: np.ndarray) -> None:
        if self._uses_adaptive_toggling_reference():
            self.env.set_toggling_projection_reference_coefficients(
                self.env.base_physical_coefficients + residual
            )
        else:
            self.env.set_toggling_projection_reference_coefficients(None)

    def _observation_for_current_operator(self, reference_residual: np.ndarray) -> np.ndarray:
        self._set_toggling_projection_reference(reference_residual)
        self.env._residual_generator_cache = None
        return self.env._get_observation().astype(np.float32)

    def _evaluate_residual(
        self,
        residual: np.ndarray,
        *,
        projection_reference_residual: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        coefficients = self.env.base_physical_coefficients + residual
        self.env.evaluate_physical_coefficients(coefficients)
        self.env.current_step = _stage_marker(self.env, self.basis_index)
        self._sync_accumulated_action(residual)
        self.env._residual_generator_cache = None
        self.env._basis_action_tangent_cache = {}
        reference_residual = (
            residual
            if projection_reference_residual is None
            else projection_reference_residual
        )
        observation = self._observation_for_current_operator(reference_residual)
        return observation, self.env._get_info()

    def _restore_best_state(self) -> None:
        self.env.physical_coefficients = self.env.base_physical_coefficients + self.best_residual
        self.env.current_operator = self._best_operator.copy()
        self.env.fidelity = float(self._best_fidelity)
        self.env.reward = float(self._best_absolute_reward)
        self.env.current_step = _stage_marker(self.env, self.basis_index)
        self._sync_accumulated_action(self.best_residual)
        self._set_toggling_projection_reference(self.best_residual)
        self.env._residual_generator_cache = None
        self.env._basis_action_tangent_cache = {}

    def _sync_accumulated_action(self, residual: np.ndarray) -> None:
        scales = np.asarray(self.env.iterative_action_scales, dtype=float)
        accumulated = np.zeros_like(residual)
        mask = np.abs(scales) > np.finfo(float).eps
        accumulated[mask] = residual[mask] / scales[mask]
        self.env.accumulated_action = accumulated

    def _rollout_seed_policy(self, seed_policy: dict[str, Any]) -> np.ndarray:
        key = f"seed::{seed_policy['model_path']}"
        cached = self._command_cache.get(key)
        if cached is not None:
            return cached.copy()
        model = _load_model(seed_policy["model_path"], seed_policy.get("algorithm", "td3"))
        seed_config = copy.deepcopy(seed_policy["env_config"])
        seed_env = make_env(seed_config)
        seed_env.reset(seed=0)
        source = self._episode_source if self._episode_source is not None else self.env
        base_rows = source.base_physical_coefficients[: seed_env.num_walsh_modes]
        _reset_iterative_episode_state(seed_env, source, base_coefficients=base_rows)
        seed_env.fidelity = seed_env._compute_fidelity()
        observation = seed_env._get_observation()
        model_shape = tuple(model.observation_space.shape)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(_adapt_observation(observation, model_shape), deterministic=True)
            observation, _, terminated, truncated, _ = seed_env.step(action)
        residual = seed_env.physical_coefficients - seed_env.base_physical_coefficients
        seed_env.close()
        target_shape = self.env.base_physical_coefficients.shape
        result = np.zeros(target_shape, dtype=float)
        rows = min(result.shape[0], residual.shape[0])
        result[:rows] = residual[:rows]
        self._command_cache[key] = result.copy()
        return result

    def _rollout_prior_stage(
        self,
        prior: dict[str, Any],
        earlier_priors: list[dict[str, Any]],
    ) -> np.ndarray:
        key = f"stage::{prior['name']}"
        cached = self._command_cache.get(key)
        if cached is not None:
            return cached.copy()
        model = _load_model(prior["model_path"], prior.get("algorithm", "sac"))
        prior_env = BestSoFarStageEnv(
            prior["env_config"],
            prior["stage"],
            earlier_priors,
            command_cache=self._command_cache,
        )
        source = self._episode_source if self._episode_source is not None else self.env
        observation, _ = prior_env.reset_from_source(source)
        model_shape = tuple(model.observation_space.shape)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(_adapt_observation(observation, model_shape), deterministic=True)
            observation, _, terminated, truncated, _ = prior_env.step(action)
        prior_residual = prior_env.best_residual.copy()
        prior_env.close()
        result = np.zeros_like(self.env.base_physical_coefficients)
        rows = min(result.shape[0], prior_residual.shape[0])
        result[:rows] = prior_residual[:rows]
        self._command_cache[key] = result.copy()
        return result

    def _compose_observation(self, probe_delta: np.ndarray) -> np.ndarray:
        best_command = self.best_residual[self.basis_index, self.train_indices] / self.command_limit
        probe_command = self._last_probe_command / self.command_limit
        context = self._control_context()
        progress = self._probe_step / max(self.probe_steps, 1)
        radius_fraction = float(np.mean(self._proposal_radius() / self.initial_radius)) if (
            self._probe_step < self.probe_steps
        ) else float(np.mean(self.final_radius / self.initial_radius))
        scalar_values = (
            [float(self._last_accepted), progress, radius_fraction]
            if self._fixed_projection_observation
            else [
                self._best_average_gate_fidelity,
                self._last_probe_average_gate_fidelity,
                float(self._last_accepted),
                progress,
                radius_fraction,
            ]
        )
        scalars = np.asarray(scalar_values, dtype=np.float32)
        observation = np.concatenate(
            [
                self._best_base_observation,
                (
                    np.asarray(probe_delta, dtype=np.float32)[self._probe_delta_indices]
                    if self._include_full_probe_delta
                    else np.array([], dtype=np.float32)
                ),
                np.clip(best_command, -1.0, 1.0).astype(np.float32),
                np.clip(probe_command, -1.0, 1.0).astype(np.float32),
                context,
                self._method_observation(),
                scalars,
            ]
        ).astype(np.float32)
        return np.clip(observation, self.observation_space.low, self.observation_space.high)

    def _method_observation_dim(self) -> int:
        if self.group not in {"gamma", "phi"}:
            return 0
        return {
            "1": 0,
            "2": 14,
            "3": 2,
            "4": 24 + self.train_indices.size,
            "combined": 0,
            "fixed_kak_toggling": 0,
        }[self.observation_method]

    def _method_feature_frame(self, info: dict[str, Any]) -> np.ndarray:
        if self.group not in {"gamma", "phi"}:
            return np.array([], dtype=np.float32)
        if self.observation_method == "2":
            return self._transverse_toggling_features()
        if self.observation_method == "3":
            return self._coherent_open_system_diagnostics()
        if self.observation_method == "4":
            tangent = self.env._basis_action_tangent_projection_observation()
            coherent = self.env._residual_projection_observation()
            return np.concatenate(
                [tangent, coherent, [float(info["average_gate_fidelity"])]]
            ).astype(np.float32)
        return np.array([], dtype=np.float32)

    def _method_observation(self) -> np.ndarray:
        if self.group not in {"gamma", "phi"}:
            return np.array([], dtype=np.float32)
        if self.observation_method in {"2", "3"}:
            return self._best_method_frame.astype(np.float32)
        if self.observation_method == "4":
            delta = self._last_method_delta.copy()
            if delta.size:
                delta[-1] = np.clip(delta[-1] / 0.1, -1.0, 1.0)
            return np.concatenate([np.clip(delta, -1.0, 1.0), self._last_probe_action]).astype(
                np.float32
            )
        return np.array([], dtype=np.float32)

    def _transverse_toggling_features(self) -> np.ndarray:
        active_modes = self.basis_index + 1
        active_basis = self.env.basis[:active_modes]
        active_coefficients = self.env.physical_coefficients[:active_modes]
        sequence = self.env._kak_exchange_segment_sequence()
        segment_unitaries = []
        midpoint_unitaries = []
        for segment in sequence:
            hamiltonians = self.env._build_kak_exchange_control_hamiltonian_bins_for_coefficients(
                segment,
                active_basis,
                active_coefficients,
            )
            segment_unitaries.append(qops.propagate_unitary(hamiltonians, self.env.segment_time))
            midpoint_unitaries.append(
                qops.propagate_unitary(hamiltonians, 0.5 * self.env.segment_time)
            )

        after_segments = [qops.II.copy() for _ in sequence]
        suffix = qops.II.copy()
        for index in range(len(sequence) - 1, -1, -1):
            after_segments[index] = suffix
            suffix = suffix @ segment_unitaries[index]

        sq_operators = []
        tq_operators = []
        midpoint_bin = min(self.env.num_time_bins // 2, self.env.num_time_bins - 1)
        effective = np.sum(
            active_coefficients * active_basis[:, midpoint_bin, None],
            axis=0,
        )
        for index, segment in enumerate(sequence):
            frame = after_segments[index] @ midpoint_unitaries[index]
            if segment.startswith("sq"):
                offset = self.env._kak_exchange_sq_offset(segment)
                for qubit_index, (x_operator, y_operator) in enumerate(
                    ((qops.X1, qops.Y1), (qops.X2, qops.Y2))
                ):
                    phi = float(effective[offset + 4 + qubit_index])
                    if self.group == "gamma":
                        operator = np.cos(phi) * x_operator + np.sin(phi) * y_operator
                    else:
                        operator = -np.sin(phi) * x_operator + np.cos(phi) * y_operator
                    transformed = frame @ operator @ frame.conj().T
                    sq_operators.append(0.5 * (transformed + transformed.conj().T))
            else:
                for operator in (qops.Z1, qops.Z2):
                    transformed = frame @ operator @ frame.conj().T
                    tq_operators.append(0.5 * (transformed + transformed.conj().T))

        values = self.env._projection_values_for_operators([*sq_operators, *tq_operators])
        scale = float(self.env_config["noise"]["detuning_observation_scale"])
        return np.clip(values / scale, -1.0, 1.0).astype(np.float32)

    def _coherent_open_system_diagnostics(self) -> np.ndarray:
        generator = self.env._residual_generator()
        pauli_operators = [operator for _, operator in self.env._pauli_projection_basis()]
        if self.env.use_superoperator:
            coherent_generators = [qops.liouvillian(operator, []) for operator in pauli_operators]
        else:
            coherent_generators = pauli_operators
        matrix = np.column_stack([value.reshape(-1) for value in coherent_generators])
        rhs = generator.reshape(-1)
        coefficients, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
        orthogonal = rhs - matrix @ coefficients
        orthogonal_fraction = np.linalg.norm(orthogonal) / max(
            np.linalg.norm(rhs), np.finfo(float).eps
        )

        nonunital_fraction = 0.0
        if self.env.use_superoperator:
            residual = self.env._residual_operator()
            identity_vector = qops.II.reshape(-1, order="F")
            nonunital = residual @ identity_vector - identity_vector
            nonunital_fraction = np.linalg.norm(nonunital) / np.linalg.norm(identity_vector)
        return np.clip(
            [float(orthogonal_fraction), float(nonunital_fraction)],
            0.0,
            1.0,
        ).astype(np.float32)

    def _control_context(self) -> np.ndarray:
        rate_scale = float(self.stage.get("rate_observation_scale", 1.0e5))
        rates = np.concatenate(
            [self.env.noise_sample.relaxation_rates, self.env.noise_sample.dephasing_rates]
        ) / rate_scale
        if self._fixed_projection_observation:
            return np.clip(rates, -1.0, 1.0).astype(np.float32)
        coefficients = self.env.base_physical_coefficients + self.best_residual
        active = coefficients[0]
        gamma = np.clip(active[GAMMA_INDICES_27] / float(self.stage.get("gamma_context_scale", 1.0e8)), -1.0, 1.0)
        phi = active[PHI_INDICES_27]
        return np.concatenate(
            [
                np.clip(rates, -1.0, 1.0),
                gamma,
                np.sin(phi),
                np.cos(phi),
            ]
        ).astype(np.float32)

    def _best_info(
        self,
        *,
        probe_agf: float,
        accepted: bool,
        reward: float,
        radius: np.ndarray | None = None,
    ) -> dict:
        self._restore_best_state()
        info = dict(self.env._get_info())
        info.update(
            {
                "reward": float(reward),
                "current_step": int(self._probe_step),
                "best_so_far_stage": self.stage_name,
                "best_so_far_group": self.group,
                "best_so_far_basis_index": self.basis_index,
                "best_so_far_probe_step": int(self._probe_step),
                "best_so_far_probe_average_gate_fidelity": float(probe_agf),
                "best_so_far_average_gate_fidelity": float(self._best_average_gate_fidelity),
                "best_so_far_accepted": bool(accepted),
                "best_so_far_residual": self.best_residual.copy(),
                "physical_residual": self.best_residual.copy(),
                "best_so_far_command": self.best_residual[
                    self.basis_index, self.train_indices
                ].copy(),
                "best_so_far_proposal_radius": (
                    self._proposal_radius().copy() if radius is None else np.asarray(radius, dtype=float).copy()
                ),
            }
        )
        return info

    def observation_metadata(self) -> dict:
        base_metadata = self.env.observation_metadata()
        base_dim = int(self.env.observation_space.shape[0])
        components = [
            {"name": "best_stage_observation", "dim": base_dim, "source": base_metadata},
        ]
        if self._include_full_probe_delta:
            components.append(
                {
                    "name": "probe_minus_previous_best_dynamic_projection",
                    "dim": int(self._probe_delta_indices.size),
                }
            )
        components.extend(
            [
                {"name": "best_normalized_command", "dim": int(self.train_indices.size)},
                {"name": "probe_normalized_command", "dim": int(self.train_indices.size)},
                {"name": "known_lindblad_rates", "dim": 4, "detuning_access": False},
            ]
        )
        if not self._fixed_projection_observation:
            components.extend(
                [
                    {"name": "gamma_context", "dim": 8, "detuning_access": False},
                    {"name": "sin_phi_context", "dim": 8, "detuning_access": False},
                    {"name": "cos_phi_context", "dim": 8, "detuning_access": False},
                ]
            )
        method_components = {
            "1": [],
            "2": [
                {
                    "name": "transverse_sq_and_tq_z_fingerprints",
                    "dim": 14,
                    "detuning_access": False,
                }
            ],
            "3": [
                {
                    "name": "coherent_orthogonal_and_nonunital_norms",
                    "dim": 2,
                    "detuning_access": False,
                }
            ],
            "4": [
                {
                    "name": "one_step_tangent_coherent_fidelity_changes",
                    "dim": 24,
                    "detuning_access": False,
                },
                {"name": "previous_normalized_probe_action", "dim": int(self.train_indices.size)},
            ],
            "combined": [],
            "fixed_kak_toggling": [],
        }
        components.extend(method_components.get(self.observation_method, []))
        components.append(
            {
                "name": (
                    "accepted_progress_radius"
                    if self._fixed_projection_observation
                    else "best_probe_accept_progress_radius"
                ),
                "dim": 3 if self._fixed_projection_observation else 5,
            }
        )
        return {
            "mode": "best_so_far_stage_features",
            "dimension": int(self.observation_space.shape[0]),
            "noise_observability": self.env_config.get("noise_observability", "hidden"),
            "gamma_phi_observation_method": self.observation_method,
            "components": components,
        }

    def close(self):
        close = getattr(self.env, "close", None)
        if close is not None:
            close()

    def __getattr__(self, name: str):
        return getattr(self.env, name)


def _resolve_stage(raw_stage: dict[str, Any], settings: dict) -> dict[str, Any]:
    stage = copy.deepcopy(raw_stage)
    group = str(stage["group"]).strip().lower()
    if group not in GROUP_INDICES:
        raise ValueError(f"unsupported best-so-far control group {group!r}")
    stage["group"] = group
    stage["train_indices"] = list(GROUP_INDICES[group])
    stage["basis_index"] = int(stage.get("basis_index", 0))
    stage["num_walsh_modes"] = int(stage.get("num_walsh_modes", stage["basis_index"] + 1))
    stage["num_time_bins"] = int(stage.get("num_time_bins", stage["num_walsh_modes"]))
    stage["probe_steps"] = int(stage.get("probe_steps", settings.get("probe_steps", 16)))
    method = str(stage.get("gamma_phi_observation_method", "combined")).strip().lower()
    method_aliases = {
        "method1": "1",
        "action_tangent": "1",
        "method2": "2",
        "transverse_toggling": "2",
        "method3": "3",
        "coherent_pauli": "3",
        "method4": "4",
        "one_step_response": "4",
        "all": "combined",
        "fixed_projection": "fixed_kak_toggling",
        "projection_only": "fixed_kak_toggling",
    }
    method = method_aliases.get(method.replace("-", "_"), method)
    if method not in {"1", "2", "3", "4", "combined", "fixed_kak_toggling"}:
        raise ValueError(f"unsupported gamma/phi observation method {method!r}")
    stage["gamma_phi_observation_method"] = method
    defaults = settings.get("group_defaults", {}).get(group, {})
    for key in ("command_limit", "initial_radius", "final_radius"):
        if key not in stage:
            if key not in defaults:
                raise ValueError(f"missing {key} for best-so-far stage {stage['name']}")
            stage[key] = defaults[key]
    if stage["basis_index"] < 0 or stage["basis_index"] >= stage["num_walsh_modes"]:
        raise ValueError(f"invalid basis index for best-so-far stage {stage['name']}")
    if stage["probe_steps"] <= 0:
        raise ValueError("best-so-far probe_steps must be positive")
    seed_policy = stage.get("seed_policy")
    deterministic_rule = stage.get("deterministic_detuning_rule")
    if seed_policy and deterministic_rule:
        raise ValueError(
            f"stage {stage['name']} cannot use both seed_policy and deterministic_detuning_rule"
        )
    if deterministic_rule and group != "alpha":
        raise ValueError("deterministic detuning initialization is only supported for alpha stages")
    if seed_policy:
        if "env_config" not in seed_policy:
            config_path = seed_policy.get("config_path")
            if not config_path:
                raise ValueError(
                    f"seed policy for stage {stage['name']} needs env_config or config_path"
                )
            seed_policy["env_config"] = load_config(config_path)
        model_path = Path(seed_policy["model_path"])
        if not model_path.exists():
            raise FileNotFoundError(f"seed policy does not exist: {model_path}")
    return stage


def _command_scale_matrix(num_modes: int, stages: list[dict[str, Any]]) -> np.ndarray:
    scales = np.zeros((num_modes, 27), dtype=float)
    for stage in stages:
        basis = int(stage["basis_index"])
        if basis >= num_modes:
            continue
        values = np.asarray(stage["command_limit"], dtype=float)
        if values.ndim == 0:
            values = np.full(len(stage["train_indices"]), float(values), dtype=float)
        scales[basis, np.asarray(stage["train_indices"], dtype=int)] = values.reshape(-1)
    return scales


def _stage_env_config(
    base_config: dict,
    stage: dict[str, Any],
    prior_stages: list[dict[str, Any]],
    settings: dict,
    *,
    control_stages: list[dict[str, Any]] | None = None,
) -> dict:
    config = copy.deepcopy(base_config)
    config.pop("best_so_far_agent", None)
    config["experiment_name"] = f"{base_config.get('experiment_name', 'best_so_far')}_{stage['name']}"
    config["num_walsh_modes"] = int(stage["num_walsh_modes"])
    config["num_time_bins"] = int(stage["num_time_bins"])
    config["disable_analytic_reference"] = True

    completed = (
        [copy.deepcopy(value) for value in control_stages]
        if control_stages is not None
        else [prior["stage"] for prior in prior_stages]
    )
    all_stages = [*completed, stage]
    union_indices = _unique_indices(all_stages)
    extra_indices = [index for index in union_indices if index not in ALPHA_INDICES_27]
    iterative = config.setdefault("iterative_constant", {})
    observed = str(config.get("noise_observability", "hidden")).lower() == "observed"
    observation_profile = str(settings.get("observation_profile", "legacy")).strip().lower()
    projection_only = observation_profile in {
        "fixed_kak_toggling",
        "fixed_projection",
        "projection_only",
    }
    if observation_profile not in {
        "legacy",
        "fixed_kak_toggling",
        "fixed_projection",
        "projection_only",
    }:
        raise ValueError(f"unsupported best-so-far observation profile {observation_profile!r}")
    observation_method = stage.get("gamma_phi_observation_method", "combined")
    is_nonalpha_stage = stage["group"] in {"gamma", "phi", "exchange"}
    include_tangent = (
        False
        if projection_only
        else not is_nonalpha_stage or observation_method in {"1", "4", "combined"}
    )
    include_coherent = (
        True
        if projection_only
        else not is_nonalpha_stage or observation_method in {"3", "4", "combined"}
    )
    projection_include_toggling = bool(
        stage.get(
            "include_toggling_z_projection",
            settings.get("projection_only_include_toggling_z_projection", True),
        )
    )
    include_legacy_toggling = (
        not observed and projection_include_toggling
        if projection_only
        else is_nonalpha_stage and observation_method == "combined"
    )
    projection_toggling_local_only = bool(
        settings.get("projection_only_toggling_z_local_only", False)
    )
    projection_toggling_control_source = str(
        settings.get("projection_only_toggling_control_source", "base")
    )
    projection_include_stage_action_toggling = bool(
        settings.get(
            "projection_only_include_stage_action_toggling_projection",
            False,
        )
    )
    include_stage_action_toggling = (
        projection_only
        and projection_include_stage_action_toggling
        and stage["group"] in {"gamma", "phi"}
    )
    projection_include_full_kak = bool(
        settings.get("projection_only_include_full_kak_observation", True)
    )
    projection_include_kak_alpha = bool(
        settings.get("projection_only_include_kak_alpha_observation", False)
    )
    projection_include_fixed_kak = bool(
        settings.get(
            "projection_only_include_fixed_kak_action_toggling_projection",
            True,
        )
    )
    projection_residual_mode = str(
        settings.get("projection_only_residual_projection", "full_pauli")
    ).strip().lower().replace("-", "_")
    projection_kak_alpha_scale = float(
        settings.get("projection_only_kak_alpha_observation_scale", 1.0e8)
    )
    iterative.update(
        {
            "basis_update_mode": "sequential",
            "steps_per_basis": [1] * int(stage["num_walsh_modes"]),
            "base_mode": "analytic",
            "scale_mode": "uniform",
            "trainable_group": "custom",
            "trainable_indices": union_indices,
            "additional_trainable_indices": extra_indices,
            "action_scale": _command_scale_matrix(int(stage["num_walsh_modes"]), all_stages).tolist(),
            "include_step_index": not projection_only,
            "include_basis_index": not projection_only,
            "include_basis_step_index": not projection_only,
            "observe_all_basis_accumulated_action": True,
            "observe_physical_accumulated_action": True,
            "observe_untied_alpha_accumulated_action": True,
            "include_alpha_accumulated_action_observation": not projection_only,
            "accumulated_action_observation_scale": float(config["noise"]["detuning_observation_scale"]),
            "include_kak_alpha_observation": (
                projection_include_kak_alpha if projection_only else True
            ),
            "kak_alpha_observation_scale": (
                projection_kak_alpha_scale if projection_only else 1.0e8
            ),
            "include_full_kak_observation": (
                projection_include_full_kak if projection_only else True
            ),
            "full_kak_observation_scale": (
                _full_kak_observation_scales_27() if projection_only else 1.0e8
            ),
            "detuning_estimator_history_length": 0,
            "residual_projection": (
                projection_residual_mode
                if projection_only
                else "full_pauli" if include_coherent else "local_z"
            ),
            "z_projection_observation_scale": float(config["noise"]["detuning_observation_scale"]),
            "include_basis_alpha_detuning_observation": False,
            "include_basis_alpha_residual_observation": False,
            "include_basis_action_tangent_projection_observation": include_tangent,
            "include_basis_action_tangent_authority_observation": include_tangent,
            "basis_action_tangent_indices": list(stage["train_indices"]),
            "basis_action_tangent_projection_scale": stage["command_limit"],
            "basis_action_tangent_authority_scale": float(config["noise"]["detuning_observation_scale"]),
            "include_toggling_z_projection_observation": include_legacy_toggling,
            "toggling_z_projection_local_only": (
                projection_only and projection_toggling_local_only
            ),
            "toggling_z_projection_reduce": "segments",
            "toggling_z_frame_point": "midpoint",
            "toggling_z_projection_scale": float(config["noise"]["detuning_observation_scale"]),
            "toggling_projection_control_source": projection_toggling_control_source,
            "include_local_action_toggling_projection_observation": (
                include_stage_action_toggling
            ),
            "local_action_toggling_role": (
                stage["group"] if include_stage_action_toggling else "gamma"
            ),
            "include_fixed_kak_action_toggling_projection_observation": (
                projection_only and projection_include_fixed_kak
            ),
            "fixed_kak_action_toggling_indices": list(stage["train_indices"]),
            "fixed_kak_action_toggling_basis_index": int(stage["basis_index"]),
            "fixed_kak_action_toggling_projection_scale": float(
                config["noise"]["detuning_observation_scale"]
            ),
            "include_toggling_belief_observation": False,
            "include_sensitivity_detuning_observation": False,
            "include_detuning_belief_observation": False,
            "clip_accumulated_action": False,
        }
    )
    if projection_only:
        iterative.update(
            {
                "clip_detuning_estimator_observations": False,
                "clip_detuning_observation": False,
                "clip_residual_projection_observation": False,
                "clip_toggling_z_projection_observation": False,
                "clip_local_action_toggling_projection_observation": False,
                "clip_fixed_kak_action_toggling_projection_observation": False,
            }
        )
    if stage.get("deterministic_detuning_rule") and not observed:
        raise ValueError("deterministic detuning initialization requires observed noise mode")
    iterative["include_detuning_observation"] = bool(
        observed and (projection_only or stage["group"] == "alpha")
    )
    if stage["group"] == "alpha" and not projection_only:
        if observed:
            iterative["include_basis_alpha_detuning_observation"] = True
            iterative["basis_alpha_detuning_observation_scale"] = float(stage["command_limit"])

    training = config.setdefault("training", {})
    episodes = int(stage.get("episodes", settings.get("stage_episodes", 10000)))
    is_final_stage = int(stage.get("chain_stage_index", 0)) == int(
        stage.get("chain_stage_count", 1)
    ) - 1
    default_eval_episodes = int(settings.get("eval_episodes", 2048))
    stage_eval_episodes = int(
        stage.get(
            "eval_episodes",
            settings.get(
                "final_stage_eval_episodes" if is_final_stage else "intermediate_stage_eval_episodes",
                default_eval_episodes,
            ),
        )
    )
    probe_steps = int(stage["probe_steps"])
    training.update(
        {
            "algorithm": "sac",
            "total_timesteps": episodes * probe_steps,
            "episode_horizon": probe_steps,
            "save_final_policy": True,
            "save_final_eval": True,
            "disable_analytic_reference": True,
            "checkpoint_disable_analytic_reference": True,
            "checkpoint_reference_cache": True,
            "checkpoint_reference_cache_size": int(settings.get("checkpoint_reference_cache_size", 128)),
            "checkpoint_eval_episodes": int(settings.get("checkpoint_eval_episodes", 128)),
            "eval_episodes": stage_eval_episodes,
            "eval_interval_episodes": int(settings.get("eval_interval_episodes", 250)),
            "checkpoint_eval_seed_start": int(settings.get("checkpoint_eval_seed_start", 2)),
            "final_eval_seed_start": int(settings.get("final_eval_seed_start", 1000000)),
            "checkpoint_metric": "average_gate_fidelity",
            "compact_outputs": True,
            "array_output_subdir": "arrays",
        }
    )
    return config


def _completed_stage_specs(
    run_dir: str | Path,
    *,
    checkpoint: str = "best",
    through_stage: str | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct frozen stage specifications from a completed run."""

    if checkpoint not in {"best", "final"}:
        raise ValueError("pretrained checkpoint must be 'best' or 'final'")
    source_dir = Path(run_dir).resolve()
    source_config = load_config(source_dir / "config.yaml")
    source_settings = copy.deepcopy(source_config["best_so_far_agent"])
    prior_specs = _configured_pretrained_stage_specs(source_settings)
    found_stage = through_stage is None
    for stage in [_resolve_stage(raw, source_settings) for raw in _expanded_raw_stages(source_settings)]:
        stage_config = _stage_env_config(source_config, stage, prior_specs, source_settings)
        model_path = source_dir / stage["name"] / f"{checkpoint}_policy" / "model.zip"
        if not model_path.exists():
            raise FileNotFoundError(f"missing pretrained stage checkpoint: {model_path}")
        prior_specs.append(
            {
                "name": stage["name"],
                "algorithm": "sac",
                "model_path": str(model_path),
                "stage": copy.deepcopy(stage),
                "env_config": copy.deepcopy(stage_config),
            }
        )
        if through_stage is not None and stage["name"] == through_stage:
            found_stage = True
            break
    if not found_stage:
        raise ValueError(f"unknown pretrained stage {through_stage!r} in {source_dir}")
    return prior_specs


def _configured_pretrained_stage_specs(settings: dict) -> list[dict[str, Any]]:
    run_dir = settings.get("pretrained_run_dir")
    if not run_dir:
        return []
    return _completed_stage_specs(
        run_dir,
        checkpoint=str(settings.get("pretrained_checkpoint", "best")).strip().lower(),
        through_stage=settings.get("pretrained_through_stage"),
    )


def _run_policy(model, env_factory: Callable, seed: int, reference_cache=None) -> dict:
    env = env_factory()
    options = None
    if reference_cache is not None:
        coefficients = reference_cache.get(seed)
        if coefficients is not None:
            options = {"reference_coefficients": coefficients}
    observation, info = env.reset(seed=seed, options=options)
    accepted = 0
    actions = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        actions.append(np.asarray(action, dtype=float).copy())
        observation, _, terminated, truncated, info = env.step(action)
        accepted += int(bool(info["best_so_far_accepted"]))
    result = {
        "fidelity": float(info["fidelity"]),
        "average_gate_fidelity": float(info["average_gate_fidelity"]),
        "accepted_probes": accepted,
        "acceptance_rate": accepted / max(len(actions), 1),
        "best_residual": np.asarray(info["best_so_far_residual"], dtype=float).copy(),
        "noise_params": np.asarray(info["noise_params"], dtype=float).copy(),
        "target_unitary": np.asarray(info["target_unitary"], dtype=np.complex128).copy(),
        "actions": np.asarray(actions, dtype=float),
    }
    env.close()
    return result


def _evaluate_model(
    model,
    config: dict,
    training_config: dict,
    env_factory: Callable,
    episodes: int,
    seed_start: int,
    reference_cache=None,
) -> tuple[dict, list[dict]]:
    seeds = _evaluation_seeds(config, episodes, 0, seed_start)
    results = [_run_policy(model, env_factory, int(seed), reference_cache) for seed in seeds]
    fidelities = np.asarray([result["fidelity"] for result in results], dtype=float)
    agfs = np.asarray([result["average_gate_fidelity"] for result in results], dtype=float)
    acceptance = np.asarray([result["acceptance_rate"] for result in results], dtype=float)
    summary = {
        "eval_episodes": episodes,
        "eval_seed_start": int(seeds[0]),
        "final_fidelity": float(np.mean(fidelities)),
        "final_fidelity_std": float(np.std(fidelities)),
        "average_gate_fidelity": float(np.mean(agfs)),
        "average_gate_fidelity_std": float(np.std(agfs)),
        "average_gate_fidelity_min": float(np.min(agfs)),
        "average_gate_fidelity_p05": float(np.quantile(agfs, 0.05)),
        "average_gate_fidelity_median": float(np.median(agfs)),
        "average_gate_fidelity_p95": float(np.quantile(agfs, 0.95)),
        "average_gate_fidelity_max": float(np.max(agfs)),
        "average_gate_fidelity_frac_ge_0p98": float(np.mean(agfs >= 0.98)),
        "probe_acceptance_rate": float(np.mean(acceptance)),
        "algorithm": training_config["algorithm"],
    }
    return summary, results


def _train_stage(
    config: dict,
    output_dir: Path,
    env_factory: Callable,
    *,
    model=None,
    reset_num_timesteps: bool = True,
) -> tuple[Any, dict]:
    algorithms, normal_action_noise_cls, base_callback_cls = _load_sb3_stack()
    training_config = normalize_training_config(config)
    if training_config["algorithm"] != "sac":
        raise ValueError("best-so-far stages require SAC")
    env = env_factory()
    metadata = env.observation_metadata()
    save_json(metadata, output_dir / "observation_metadata.json")
    model_cls = algorithms["sac"]
    if model is None:
        model = model_cls(
            training_config["policy"],
            env,
            seed=config.get("seed"),
            **_model_kwargs(training_config, env, normal_action_noise_cls),
        )
    else:
        model.set_env(env)

    eval_episodes = int(training_config.get("checkpoint_eval_episodes", 128))
    eval_seed_start = int(training_config.get("checkpoint_eval_seed_start", 2))
    eval_seeds = _evaluation_seeds(config, eval_episodes, 0, eval_seed_start)
    reference_cache = _make_checkpoint_reference_cache(config, eval_seeds, True)
    if reference_cache is not None:
        save_json(
            {
                "enabled": True,
                "eval_episodes": eval_episodes,
                "eval_seed_start": eval_seed_start,
                "cached_seeds": reference_cache.seeds,
            },
            output_dir / "checkpoint_reference_cache.json",
        )
    eval_freq = int(training_config.get("eval_interval_episodes", 250)) * int(
        training_config["episode_horizon"]
    )
    learning_starts = int(training_config.get("learning_starts", 0))

    class BestSoFarEvalCallback(base_callback_cls):
        def __init__(self):
            super().__init__()
            self.best_score = -np.inf

        def _on_step(self) -> bool:
            if self.n_calls % eval_freq != 0:
                return True
            summary, _ = _evaluate_model(
                self.model,
                config,
                training_config,
                env_factory,
                eval_episodes,
                eval_seed_start,
                reference_cache,
            )
            row = {
                "total_timesteps": int(self.num_timesteps),
                "total_episodes": float(self.num_timesteps) / training_config["episode_horizon"],
                **summary,
                **_flatten_observation_metadata(metadata),
            }
            append_metric_row(output_dir / "training_eval.csv", row)
            if self.num_timesteps < learning_starts:
                return True
            score = float(summary["average_gate_fidelity"])
            if score > self.best_score:
                self.best_score = score
                best_dir = output_dir / "best_policy"
                best_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(str(best_dir / "model"))
                save_json(
                    {"checkpoint_metric": "average_gate_fidelity", "checkpoint_score": score, **row},
                    output_dir / "best_training_eval.json",
                )
            return True

    model.learn(
        total_timesteps=int(training_config["total_timesteps"]),
        callback=BestSoFarEvalCallback(),
        reset_num_timesteps=reset_num_timesteps,
    )
    final_dir = output_dir / "final_policy"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir / "model"))
    best_path = output_dir / "best_policy" / "model.zip"
    if not best_path.exists():
        best_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(best_path.with_suffix("")))

    final_episodes = int(training_config.get("eval_episodes", 2048))
    final_seed_start = int(training_config.get("final_eval_seed_start", 1000000))
    if final_episodes <= 0:
        best_record_path = output_dir / "best_training_eval.json"
        best_summary = load_json(best_record_path) if best_record_path.exists() else {}
        skipped_summary = {
            "eval_skipped": True,
            "reason": "intermediate stage; final held-out evaluation is reserved for the final chain",
            **_flatten_observation_metadata(metadata),
        }
        save_json(skipped_summary, output_dir / "eval_summary.json")
        save_json(skipped_summary, output_dir / "final_eval_summary.json")
        env.close()
        return model, best_summary
    best_model = model_cls.load(str(best_path), device="auto")
    best_summary, best_results = _evaluate_model(
        best_model,
        config,
        training_config,
        env_factory,
        final_episodes,
        final_seed_start,
    )
    final_summary, final_results = _evaluate_model(
        model,
        config,
        training_config,
        env_factory,
        final_episodes,
        final_seed_start,
    )
    save_json({**best_summary, **_flatten_observation_metadata(metadata)}, output_dir / "eval_summary.json")
    save_json({**final_summary, **_flatten_observation_metadata(metadata)}, output_dir / "final_eval_summary.json")
    array_dir = output_dir / str(training_config.get("array_output_subdir", "arrays"))
    array_dir.mkdir(parents=True, exist_ok=True)
    for prefix, results in (("", best_results), ("final_", final_results)):
        np.save(array_dir / f"{prefix}eval_average_gate_fidelities.npy", [r["average_gate_fidelity"] for r in results])
        np.save(array_dir / f"{prefix}eval_final_fidelities.npy", [r["fidelity"] for r in results])
        np.save(array_dir / f"{prefix}eval_best_residuals.npy", [r["best_residual"] for r in results])
        np.save(array_dir / f"{prefix}eval_noise_samples.npy", [r["noise_params"] for r in results])
        np.save(array_dir / f"{prefix}eval_target_unitaries.npy", [r["target_unitary"] for r in results])
    env.close()
    return model, best_summary


def _persistent_context_specs(
    latest_specs: dict[str, dict[str, Any]],
    template_names: list[str],
    current_template: str,
) -> list[dict[str, Any]]:
    """Return one latest frozen policy per other coordinate in canonical order."""

    return [
        copy.deepcopy(latest_specs[name])
        for name in template_names
        if name != current_template and name in latest_specs
    ]


def _persistent_templates(settings: dict[str, Any]) -> list[dict[str, Any]]:
    templates = [
        _resolve_stage(copy.deepcopy(raw), settings)
        for raw in settings.get("stages", [])
    ]
    if not templates:
        raise ValueError("best_so_far_agent.stages must contain at least one stage")
    names = [str(stage["name"]) for stage in templates]
    if len(set(names)) != len(names):
        raise ValueError("persistent best-so-far stage names must be unique")

    seed_policies = [stage["seed_policy"] for stage in templates if stage.get("seed_policy")]
    if len(seed_policies) > 1:
        first = seed_policies[0]
        if any(policy != first for policy in seed_policies[1:]):
            raise ValueError("persistent coordinate stages support one shared accumulation seed policy")
    global_seed = copy.deepcopy(seed_policies[0]) if seed_policies else None
    for stage in templates:
        stage["template_name"] = str(stage["name"])
        stage.pop("seed_policy", None)
        if global_seed is not None:
            stage["global_seed_policy"] = copy.deepcopy(global_seed)
    return templates


def _train_persistent_coordinate_agents(
    config: dict,
    output_path: Path,
    settings: dict[str, Any],
) -> None:
    templates = _persistent_templates(settings)
    template_names = [str(stage["template_name"]) for stage in templates]
    iterations = int(settings.get("iterations", 1))
    if iterations <= 0:
        raise ValueError("best_so_far_agent.iterations must be positive")
    total_stages = iterations * len(templates)
    latest_specs: dict[str, dict[str, Any]] = {}
    persistent_models: dict[str, Any] = {}
    summaries = []

    for iteration in range(1, iterations + 1):
        for template_index, template in enumerate(templates):
            template_name = str(template["template_name"])
            chain_index = (iteration - 1) * len(templates) + template_index
            stage = copy.deepcopy(template)
            stage.update(
                {
                    "name": f"iter{iteration:02d}_{template_name}",
                    "iteration": iteration,
                    "chain_stage_index": chain_index,
                    "chain_stage_count": total_stages,
                }
            )
            context_specs = _persistent_context_specs(
                latest_specs,
                template_names,
                template_name,
            )
            stage_dir = output_path / stage["name"]
            stage_dir.mkdir(parents=True, exist_ok=True)
            stage_config = _stage_env_config(
                config,
                stage,
                context_specs,
                settings,
                control_stages=templates,
            )
            dump_config(stage_config, stage_dir / "stage_config.yaml")
            save_json(
                {
                    "stage": stage,
                    "persistent_agent_slot": template_name,
                    "continued_from_previous_iteration": template_name in persistent_models,
                    "latest_other_policy_names": [spec["name"] for spec in context_specs],
                    "context_semantics": (
                        "one latest frozen policy per other coordinate; current coordinate omitted"
                    ),
                    "proposal_semantics": "probe around best; accept improvements; deploy best command",
                },
                stage_dir / "stage_spec.json",
            )
            frozen_context = copy.deepcopy(context_specs)
            env_factory = (
                lambda stage_config=stage_config, stage=stage, frozen_context=frozen_context: BestSoFarStageEnv(
                    stage_config,
                    stage,
                    frozen_context,
                )
            )
            model, eval_summary = _train_stage(
                stage_config,
                stage_dir,
                env_factory,
                model=persistent_models.get(template_name),
                reset_num_timesteps=template_name not in persistent_models,
            )
            best_path = stage_dir / "best_policy" / "model.zip"
            model.set_parameters(str(best_path), exact_match=True)
            persistent_dir = output_path / "persistent_policies" / template_name
            persistent_dir.mkdir(parents=True, exist_ok=True)
            model.save(str(persistent_dir / "model"))
            persistent_models[template_name] = model
            completed = {
                "name": stage["name"],
                "template_name": template_name,
                "algorithm": "sac",
                "model_path": str(best_path),
                "stage": copy.deepcopy(stage),
                "env_config": copy.deepcopy(stage_config),
            }
            latest_specs[template_name] = completed
            summaries.append(
                {
                    "name": stage["name"],
                    "persistent_agent_slot": template_name,
                    "model_path": str(best_path),
                    "eval_summary": eval_summary,
                }
            )
            _MODEL_CACHE.clear()
            save_json(
                {
                    "persistent_agent_count": len(persistent_models),
                    "persistent_agent_slots": template_names,
                    "latest_policy_by_slot": {
                        name: spec["model_path"] for name, spec in latest_specs.items()
                    },
                    "completed_updates": summaries,
                },
                output_path / "stage_summary.json",
            )


def train_best_so_far_agent(config: dict, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dump_config(config, output_path / "config.yaml")
    settings = copy.deepcopy(config.get("best_so_far_agent", {}))
    if bool(settings.get("persistent_coordinate_agents", False)):
        _train_persistent_coordinate_agents(config, output_path, settings)
        return
    raw_stages = _expanded_raw_stages(settings)
    if not raw_stages:
        raise ValueError("best_so_far_agent.stages must contain at least one stage")
    stages = [_resolve_stage(stage, settings) for stage in raw_stages]
    prior_specs = _configured_pretrained_stage_specs(settings)
    pretrained_names = [prior["name"] for prior in prior_specs]
    summaries = []
    for stage in stages:
        stage_dir = output_path / stage["name"]
        stage_dir.mkdir(parents=True, exist_ok=True)
        stage_config = _stage_env_config(config, stage, prior_specs, settings)
        dump_config(stage_config, stage_dir / "stage_config.yaml")
        save_json(
            {
                "stage": stage,
                "prior_stage_names": [prior["name"] for prior in prior_specs],
                "proposal_semantics": "probe around best; accept improvements; deploy best command",
            },
            stage_dir / "stage_spec.json",
        )
        frozen_priors = copy.deepcopy(prior_specs)
        env_factory = lambda stage_config=stage_config, stage=stage, frozen_priors=frozen_priors: BestSoFarStageEnv(
            stage_config,
            stage,
            frozen_priors,
        )
        model, eval_summary = _train_stage(stage_config, stage_dir, env_factory)
        del model
        best_path = stage_dir / "best_policy" / "model.zip"
        completed = {
            "name": stage["name"],
            "algorithm": "sac",
            "model_path": str(best_path),
            "stage": copy.deepcopy(stage),
            "env_config": copy.deepcopy(stage_config),
        }
        prior_specs.append(completed)
        summaries.append({"name": stage["name"], "model_path": str(best_path), "eval_summary": eval_summary})
        save_json(
            {
                "pretrained_stages": pretrained_names,
                "completed_stages": summaries,
            },
            output_path / "stage_summary.json",
        )


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)

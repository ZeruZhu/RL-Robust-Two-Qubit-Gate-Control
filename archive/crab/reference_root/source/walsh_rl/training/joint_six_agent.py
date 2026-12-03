"""Joint multi-head SAC search over action groups and Walsh bases."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import torch as th
from torch import nn

from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp
from stable_baselines3.sac.policies import Actor, SACPolicy

from .._compat import EnvBase, spaces
from ..config import dump_config, load_config
from .best_so_far import _adapt_observation, _evaluate_model, _load_model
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
BLOCK_SPECS = {
    "alpha_b0": ("alpha_b0", "alpha", 0),
    "alpha_b1": ("alpha_b1", "alpha", 1),
    "gamma_b0": ("gamma_b0", "gamma", 0),
    "gamma_b1": ("gamma_b1", "gamma", 1),
    "phi_b0": ("phi_b0", "phi", 0),
    "phi_b1": ("phi_b1", "phi", 1),
    "exchange_b0": ("exchange_b0", "exchange", 0),
    "exchange_b1": ("exchange_b1", "exchange", 1),
}
DEFAULT_BLOCK_NAMES = [
    "alpha_b0",
    "alpha_b1",
    "gamma_b0",
    "gamma_b1",
    "phi_b0",
    "phi_b1",
]


def _resolve_blocks(settings: dict[str, Any]) -> list[tuple[str, str, int]]:
    names = settings.get("blocks", DEFAULT_BLOCK_NAMES)
    result = []
    for raw_name in names:
        name = str(raw_name)
        if name not in BLOCK_SPECS:
            raise ValueError(f"unsupported joint actor block {name!r}")
        result.append(BLOCK_SPECS[name])
    if len({name for name, _, _ in result}) != len(result):
        raise ValueError("joint actor blocks must not contain duplicates")
    return result


class _AgentHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        net_arch: Sequence[int],
        activation_fn: type[nn.Module],
    ):
        super().__init__()
        layers = create_mlp(input_dim, -1, list(net_arch), activation_fn)
        self.latent = nn.Sequential(*layers)
        latent_dim = int(net_arch[-1]) if net_arch else input_dim
        self.mean = nn.Linear(latent_dim, output_dim)
        self.log_std = nn.Linear(latent_dim, output_dim)

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        latent = self.latent(features)
        return self.mean(latent), self.log_std(latent)


class SixHeadActor(Actor):
    """Independent actor heads sharing only the input feature extractor."""

    def __init__(
        self,
        *args,
        agent_action_dims: Sequence[int],
        head_net_arch: Sequence[int],
        **kwargs,
    ):
        if bool(kwargs.get("use_sde", False)):
            raise ValueError("SixHeadActor does not support generalized state-dependent exploration")
        kwargs["net_arch"] = []
        super().__init__(*args, **kwargs)
        del self.mu
        del self.log_std
        self.agent_action_dims = tuple(int(value) for value in agent_action_dims)
        self.head_net_arch = tuple(int(value) for value in head_net_arch)
        if sum(self.agent_action_dims) != int(np.prod(self.action_space.shape)):
            raise ValueError("multi-head action dimensions do not match the environment action space")
        self.agent_heads = nn.ModuleList(
            [
                _AgentHead(
                    self.features_dim,
                    action_dim,
                    self.head_net_arch,
                    self.activation_fn,
                )
                for action_dim in self.agent_action_dims
            ]
        )

    def get_action_dist_params(self, obs):
        features = self.extract_features(obs, self.features_extractor)
        parameters = [head(features) for head in self.agent_heads]
        mean_actions = th.cat([value[0] for value in parameters], dim=1)
        log_std = th.cat([value[1] for value in parameters], dim=1)
        return mean_actions, th.clamp(log_std, -20.0, 2.0), {}


class SixHeadSACPolicy(SACPolicy):
    """SAC policy with independent actor heads and centralized twin critics."""

    def __init__(
        self,
        *args,
        agent_action_dims: Sequence[int] = (8, 8, 8, 8, 8, 8),
        head_net_arch: Sequence[int] = (64, 64),
        **kwargs,
    ):
        self.agent_action_dims = tuple(int(value) for value in agent_action_dims)
        self.head_net_arch = tuple(int(value) for value in head_net_arch)
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> SixHeadActor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        actor_kwargs.update(
            {
                "agent_action_dims": self.agent_action_dims,
                "head_net_arch": self.head_net_arch,
            }
        )
        return SixHeadActor(**actor_kwargs).to(self.device)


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


def _group_vector(
    settings: dict[str, Any],
    blocks: Sequence[tuple[str, str, int]],
    key: str,
) -> np.ndarray:
    values = []
    defaults = settings["group_defaults"]
    for _, group, _ in blocks:
        values.extend([float(defaults[group][key])] * len(GROUP_INDICES[group]))
    return np.asarray(values, dtype=float)


def _dynamic_projection_indices(env) -> np.ndarray:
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
    for component in env.observation_metadata()["components"]:
        dimension = int(component["dim"])
        if component["name"] in dynamic_names:
            result.extend(range(offset, offset + dimension))
        offset += dimension
    return np.asarray(result, dtype=int)


class JointSixAgentBestSoFarEnv(EnvBase):
    """Evaluate one simultaneous proposal from all actor heads per step."""

    metadata = {"render_modes": []}

    def __init__(self, env_config: dict, settings: dict[str, Any]):
        super().__init__()
        self.env_config = copy.deepcopy(env_config)
        self.settings = copy.deepcopy(settings)
        self.env = make_env(self.env_config)
        self.blocks = _resolve_blocks(settings)
        self._fixed_projection_observation = str(
            settings.get("observation_profile", "legacy")
        ).strip().lower() in {
            "fixed_kak_toggling",
            "fixed_projection",
            "projection_only",
        }
        self.probe_steps = int(settings["probe_steps"])
        self.command_limit = _group_vector(settings, self.blocks, "command_limit")
        self.initial_radius = _group_vector(settings, self.blocks, "initial_radius")
        self.final_radius = _group_vector(settings, self.blocks, "final_radius")
        self.block_slices: dict[str, slice] = {}
        self.command_basis = []
        self.command_indices = []
        offset = 0
        for name, group, basis_index in self.blocks:
            indices = GROUP_INDICES[group]
            self.block_slices[name] = slice(offset, offset + len(indices))
            self.command_basis.extend([basis_index] * len(indices))
            self.command_indices.extend(indices)
            offset += len(indices)
        self.command_basis = np.asarray(self.command_basis, dtype=int)
        self.command_indices = np.asarray(self.command_indices, dtype=int)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(offset,), dtype=np.float32)

        base_low = np.asarray(self.env.observation_space.low, dtype=np.float32).reshape(-1)
        base_high = np.asarray(self.env.observation_space.high, dtype=np.float32).reshape(-1)
        self._probe_delta_indices = (
            _dynamic_projection_indices(self.env)
            if self._fixed_projection_observation
            else np.arange(base_low.size, dtype=int)
        )
        delta_low = base_low[self._probe_delta_indices] - base_high[self._probe_delta_indices]
        delta_high = base_high[self._probe_delta_indices] - base_low[self._probe_delta_indices]
        command_copies = 2 if self._fixed_projection_observation else 3
        command_low = -np.ones(command_copies * offset, dtype=np.float32)
        command_high = np.ones(command_copies * offset, dtype=np.float32)
        context_dim = 4 if self._fixed_projection_observation else 0
        context_low = -np.ones(context_dim, dtype=np.float32)
        context_high = np.ones(context_dim, dtype=np.float32)
        scalar_dim = 3 if self._fixed_projection_observation else 5
        scalar_low = np.zeros(scalar_dim, dtype=np.float32)
        scalar_high = np.ones(scalar_dim, dtype=np.float32)
        self.observation_space = spaces.Box(
            np.concatenate([base_low, delta_low, command_low, context_low, scalar_low]),
            np.concatenate([base_high, delta_high, command_high, context_high, scalar_high]),
            dtype=np.float32,
        )

        seed_policy = settings.get("seed_policy")
        self.seed_policy = copy.deepcopy(seed_policy) if seed_policy else None
        if self.seed_policy:
            self.seed_policy["env_config"] = load_config(self.seed_policy["config_path"])
        self._episode_source = None
        self._probe_step = 0
        self.best_residual = np.zeros_like(self.env.base_physical_coefficients)
        self._best_base_observation = None
        self._best_operator = None
        self._best_fidelity = 0.0
        self._best_average_gate_fidelity = 0.0
        self._best_absolute_reward = 0.0
        self._last_probe_observation = None
        self._last_probe_command = np.zeros(offset, dtype=float)
        self._last_probe_average_gate_fidelity = 0.0
        self._last_accepted = False
        self._last_action = np.zeros(offset, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        self._episode_source = _task_snapshot(self.env)
        self.env._detuning_estimator_history = []
        residual = np.zeros_like(self.env.base_physical_coefficients)
        if self.seed_policy:
            seed_residual = self._rollout_seed_policy()
            residual[0, ALPHA_INDICES_27] = seed_residual[0, ALPHA_INDICES_27]
        command = np.clip(self._flatten_command(residual), -self.command_limit, self.command_limit)
        self.best_residual = self._with_command(residual, command)
        self._probe_step = 0
        self._evaluate_and_store_best(self.best_residual)
        self._last_probe_observation = self._best_base_observation.copy()
        self._last_probe_command = command.copy()
        self._last_probe_average_gate_fidelity = self._best_average_gate_fidelity
        self._last_accepted = False
        self._last_action = np.zeros_like(self._last_action)
        info = self._best_info(self._best_average_gate_fidelity, False, 0.0)
        return self._compose_observation(np.zeros_like(self._best_base_observation)), info

    def _rollout_seed_policy(self) -> np.ndarray:
        model = _load_model(self.seed_policy["model_path"], self.seed_policy.get("algorithm", "td3"))
        seed_env = make_env(copy.deepcopy(self.seed_policy["env_config"]))
        seed_env.reset(seed=0)
        source = self._episode_source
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
        result = np.zeros_like(self.env.base_physical_coefficients)
        rows = min(result.shape[0], residual.shape[0])
        result[:rows, ALPHA_INDICES_27] = residual[:rows, ALPHA_INDICES_27]
        seed_env.close()
        return result

    def step(self, action):
        if self._probe_step >= self.probe_steps:
            raise RuntimeError("joint best-so-far episode is complete; call reset")
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).reshape(-1)
        if action.shape != self.action_space.shape:
            raise ValueError(f"joint action must have shape {self.action_space.shape}, got {action.shape}")

        previous_best_observation = self._best_base_observation.copy()
        previous_agf = self._best_average_gate_fidelity
        previous_potential = self._potential(previous_agf)
        previous_feature = self.env._detuning_estimator_base_features()
        self.env._push_detuning_estimator_history(previous_feature)
        radius = self._proposal_radius()
        best_command = self._flatten_command(self.best_residual)
        proposal_command = np.clip(
            best_command + radius * action,
            -self.command_limit,
            self.command_limit,
        )
        proposal_residual = self._with_command(self.best_residual, proposal_command)
        probe_observation, probe_info = self._evaluate_residual(proposal_residual)
        probe_agf = float(probe_info["average_gate_fidelity"])
        accepted = probe_agf > previous_agf
        if accepted:
            self.best_residual = proposal_residual
            self._best_base_observation = probe_observation.copy()
            self._best_operator = self.env.current_operator.copy()
            self._best_fidelity = float(self.env.fidelity)
            self._best_average_gate_fidelity = probe_agf
            self._best_absolute_reward = float(self.env.reward)
        else:
            self._restore_best_state()
            self._best_base_observation = self.env._get_observation().astype(np.float32)

        self._probe_step += 1
        self._last_probe_observation = probe_observation.copy()
        self._last_probe_command = proposal_command.copy()
        self._last_probe_average_gate_fidelity = probe_agf
        self._last_accepted = bool(accepted)
        self._last_action = action.copy()
        reward = max(0.0, self._potential(self._best_average_gate_fidelity) - previous_potential)
        delta = probe_observation - previous_best_observation
        truncated = self._probe_step >= self.probe_steps
        info = self._best_info(probe_agf, accepted, reward, radius)
        return self._compose_observation(delta), float(reward), False, truncated, info

    def _proposal_radius(self) -> np.ndarray:
        if self.probe_steps <= 1:
            return self.final_radius.copy()
        fraction = self._probe_step / (self.probe_steps - 1)
        return self.initial_radius * np.power(self.final_radius / self.initial_radius, fraction)

    def _flatten_command(self, residual: np.ndarray) -> np.ndarray:
        return residual[self.command_basis, self.command_indices].astype(float)

    def _with_command(self, residual: np.ndarray, command: np.ndarray) -> np.ndarray:
        result = residual.copy()
        result[self.command_basis, self.command_indices] = command
        return result

    def _sync_accumulated_action(self, residual: np.ndarray) -> None:
        scales = np.asarray(self.env.iterative_action_scales, dtype=float)
        accumulated = np.zeros_like(residual)
        mask = np.abs(scales) > np.finfo(float).eps
        accumulated[mask] = residual[mask] / scales[mask]
        self.env.accumulated_action = accumulated

    def _evaluate_residual(self, residual: np.ndarray):
        self.env.evaluate_physical_coefficients(self.env.base_physical_coefficients + residual)
        self._sync_accumulated_action(residual)
        self.env._residual_generator_cache = None
        self.env._basis_action_tangent_cache = {}
        observation = self.env._get_observation().astype(np.float32)
        return observation, self.env._get_info()

    def _evaluate_and_store_best(self, residual: np.ndarray) -> None:
        observation, info = self._evaluate_residual(residual)
        self._best_base_observation = observation.copy()
        self._best_operator = self.env.current_operator.copy()
        self._best_fidelity = float(info["fidelity"])
        self._best_average_gate_fidelity = float(info["average_gate_fidelity"])
        self._best_absolute_reward = float(self.env.reward)

    def _restore_best_state(self) -> None:
        self.env.physical_coefficients = self.env.base_physical_coefficients + self.best_residual
        self.env.current_operator = self._best_operator.copy()
        self.env.fidelity = float(self._best_fidelity)
        self.env.reward = float(self._best_absolute_reward)
        self._sync_accumulated_action(self.best_residual)
        self.env._residual_generator_cache = None
        self.env._basis_action_tangent_cache = {}

    def _potential(self, average_gate_fidelity: float) -> float:
        eps = float(self.env_config.get("reward_eps", 1e-8))
        return float(-np.log10(max(eps, 1.0 - np.clip(average_gate_fidelity, 0.0, 1.0))))

    def _compose_observation(self, probe_delta: np.ndarray) -> np.ndarray:
        best_command = self._flatten_command(self.best_residual) / self.command_limit
        probe_command = self._last_probe_command / self.command_limit
        progress = self._probe_step / max(self.probe_steps, 1)
        radius_fraction = float(np.mean(self._proposal_radius() / self.initial_radius)) if (
            self._probe_step < self.probe_steps
        ) else float(np.mean(self.final_radius / self.initial_radius))
        if self._fixed_projection_observation:
            rate_scale = float(self.settings.get("rate_observation_scale", 1.0e5))
            rates = np.concatenate(
                [
                    self.env.noise_sample.relaxation_rates,
                    self.env.noise_sample.dephasing_rates,
                ]
            ) / rate_scale
            scalars = np.asarray(
                [float(self._last_accepted), progress, radius_fraction],
                dtype=np.float32,
            )
            observation = np.concatenate(
                [
                    self._best_base_observation,
                    np.asarray(probe_delta, dtype=np.float32)[self._probe_delta_indices],
                    np.clip(best_command, -1.0, 1.0),
                    np.clip(probe_command, -1.0, 1.0),
                    np.clip(rates, -1.0, 1.0),
                    scalars,
                ]
            ).astype(np.float32)
        else:
            scalars = np.asarray(
                [
                    self._best_average_gate_fidelity,
                    self._last_probe_average_gate_fidelity,
                    float(self._last_accepted),
                    progress,
                    radius_fraction,
                ],
                dtype=np.float32,
            )
            observation = np.concatenate(
                [
                    self._best_base_observation,
                    np.asarray(probe_delta, dtype=np.float32),
                    np.clip(best_command, -1.0, 1.0),
                    np.clip(probe_command, -1.0, 1.0),
                    self._last_action,
                    scalars,
                ]
            ).astype(np.float32)
        return np.clip(observation, self.observation_space.low, self.observation_space.high)

    def _best_info(self, probe_agf: float, accepted: bool, reward: float, radius=None) -> dict:
        self._restore_best_state()
        info = dict(self.env._get_info())
        info.update(
            {
                "reward": float(reward),
                "current_step": int(self._probe_step),
                "best_so_far_accepted": bool(accepted),
                "best_so_far_probe_average_gate_fidelity": float(probe_agf),
                "best_so_far_average_gate_fidelity": float(self._best_average_gate_fidelity),
                "best_so_far_residual": self.best_residual.copy(),
                "physical_residual": self.best_residual.copy(),
                "best_so_far_command": self._flatten_command(self.best_residual),
                "best_so_far_proposal_radius": (
                    self._proposal_radius().copy() if radius is None else np.asarray(radius).copy()
                ),
            }
        )
        return info

    def observation_metadata(self) -> dict:
        base = self.env.observation_metadata()
        base_dim = int(self.env.observation_space.shape[0])
        action_dim = int(self.action_space.shape[0])
        if self._fixed_projection_observation:
            components = [
                {"name": "best_base_observation", "dim": base_dim, "source": base},
                {
                    "name": "probe_minus_previous_best_dynamic_projection",
                    "dim": int(self._probe_delta_indices.size),
                },
                {"name": "best_normalized_joint_command", "dim": action_dim},
                {"name": "probe_normalized_joint_command", "dim": action_dim},
                {"name": "known_lindblad_rates", "dim": 4, "detuning_access": False},
                {"name": "accepted_progress_radius", "dim": 3},
            ]
        else:
            components = [
                {"name": "best_base_observation", "dim": base_dim, "source": base},
                {"name": "probe_minus_previous_best", "dim": base_dim},
                {"name": "best_normalized_joint_command", "dim": action_dim},
                {"name": "probe_normalized_joint_command", "dim": action_dim},
                {"name": "last_joint_actor_action", "dim": action_dim},
                {"name": "best_probe_accept_progress_radius", "dim": 5},
            ]
        return {
            "mode": f"joint_{len(self.blocks)}_agent_best_so_far",
            "dimension": int(self.observation_space.shape[0]),
            "noise_observability": self.env_config.get("noise_observability"),
            "components": components,
            "actor_heads": [
                {
                    "name": name,
                    "group": group,
                    "basis_index": basis,
                    "dim": len(GROUP_INDICES[group]),
                }
                for name, group, basis in self.blocks
            ],
        }

    def close(self):
        self.env.close()


def prepare_joint_env_config(config: dict, settings: dict[str, Any]) -> dict:
    result = copy.deepcopy(config)
    result.pop("joint_six_agent", None)
    result.pop("joint_multi_agent", None)
    blocks = _resolve_blocks(settings)
    result["num_walsh_modes"] = 2
    result["num_time_bins"] = 2
    groups = list(dict.fromkeys(group for _, group, _ in blocks))
    all_indices = list(dict.fromkeys(index for group in groups for index in GROUP_INDICES[group]))
    additional_indices = [index for index in all_indices if index not in ALPHA_INDICES_27]
    limits = {
        group: float(settings["group_defaults"][group]["command_limit"])
        for group in groups
    }
    action_scale = np.ones((2, 27), dtype=float)
    for _, group, basis_index in blocks:
        action_scale[basis_index, GROUP_INDICES[group]] = limits[group]
    iterative = result.setdefault("iterative_constant", {})
    observed = str(result.get("noise_observability", "hidden")).strip().lower() == "observed"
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
        raise ValueError(f"unsupported joint observation profile {observation_profile!r}")
    projection_pairs = [
        [basis_index, coefficient_index]
        for _, group, basis_index in blocks
        for coefficient_index in GROUP_INDICES[group]
    ]
    full_kak_scales = np.full(27, 1.0e8, dtype=float)
    full_kak_scales[PHI_INDICES_27] = np.pi
    iterative.update(
        {
            "basis_update_mode": "sequential",
            "steps_per_basis": [1, 1],
            "base_mode": "analytic",
            "scale_mode": "uniform",
            "trainable_group": "custom",
            "trainable_indices": all_indices,
            "additional_trainable_indices": additional_indices,
            "action_scale": action_scale.tolist(),
            "include_step_index": not projection_only,
            "include_basis_index": not projection_only,
            "include_basis_step_index": not projection_only,
            "include_detuning_observation": bool(observed),
            "clip_detuning_estimator_observations": False,
            "clip_detuning_observation": False,
            "include_kak_alpha_observation": not projection_only,
            "kak_alpha_observation_scale": 1e8,
            "include_full_kak_observation": True,
            "full_kak_observation_scale": (
                full_kak_scales.tolist() if projection_only else 1e8
            ),
            "residual_projection": "full_pauli",
            "z_projection_observation_scale": float(result["noise"]["detuning_observation_scale"]),
            "detuning_estimator_history_length": (
                0 if projection_only else int(settings.get("history_length", 4))
            ),
            "observe_all_basis_accumulated_action": True,
            "observe_physical_accumulated_action": True,
            "observe_untied_alpha_accumulated_action": True,
            "include_alpha_accumulated_action_observation": not projection_only,
            "accumulated_action_observation_scale": float(result["noise"]["detuning_observation_scale"]),
            "include_extra_accumulated_action_observation": not projection_only,
            "extra_accumulated_action_observation_scale": 1.0,
            "include_toggling_z_projection_observation": not observed,
            "toggling_z_projection_reduce": "segments",
            "toggling_z_frame_point": "midpoint",
            "toggling_z_projection_scale": float(result["noise"]["detuning_observation_scale"]),
            "include_fixed_kak_action_toggling_projection_observation": projection_only,
            "fixed_kak_action_toggling_pairs": projection_pairs,
            "fixed_kak_action_toggling_projection_scale": float(
                result["noise"]["detuning_observation_scale"]
            ),
            "include_basis_alpha_detuning_observation": False,
            "include_basis_alpha_residual_observation": False,
            "include_basis_action_tangent_projection_observation": False,
            "include_basis_action_tangent_authority_observation": False,
            "clip_accumulated_action": False,
        }
    )
    if projection_only:
        iterative.update(
            {
                "clip_residual_projection_observation": False,
                "clip_toggling_z_projection_observation": False,
                "clip_fixed_kak_action_toggling_projection_observation": False,
            }
        )
    training = result.setdefault("training", {})
    episodes = int(settings["episodes"])
    probe_steps = int(settings["probe_steps"])
    training.update(
        {
            "algorithm": "sac",
            "total_timesteps": episodes * probe_steps,
            "episode_horizon": probe_steps,
            "disable_analytic_reference": True,
            "checkpoint_disable_analytic_reference": True,
            "checkpoint_reference_cache": True,
            "checkpoint_reference_cache_size": int(settings.get("checkpoint_reference_cache_size", 32)),
            "checkpoint_eval_episodes": int(settings.get("checkpoint_eval_episodes", 32)),
            "eval_interval_episodes": int(settings.get("eval_interval_episodes", 1000)),
            "eval_episodes": int(settings.get("eval_episodes", 2048)),
            "checkpoint_eval_seed_start": int(settings.get("checkpoint_eval_seed_start", 2)),
            "final_eval_seed_start": int(settings.get("final_eval_seed_start", 1000000)),
            "checkpoint_metric": "average_gate_fidelity",
            "compact_outputs": True,
            "array_output_subdir": "arrays",
        }
    )
    return result


def train_joint_six_agent(config: dict, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    settings_key = "joint_multi_agent" if "joint_multi_agent" in config else "joint_six_agent"
    settings = copy.deepcopy(config[settings_key])
    env_config = prepare_joint_env_config(config, settings)
    dump_config(config, output_path / "config.yaml")
    dump_config(env_config, output_path / "env_config.yaml")
    training_config = normalize_training_config(env_config)
    _, normal_action_noise_cls, base_callback_cls = _load_sb3_stack()
    env_factory: Callable = lambda: JointSixAgentBestSoFarEnv(env_config, settings)
    env = env_factory()
    metadata = env.observation_metadata()
    save_json(metadata, output_path / "observation_metadata.json")
    save_json(
        {
            "training_semantics": (
                f"{len(metadata['actor_heads'])} independent actor heads, centralized SAC critics"
            ),
            "proposal_semantics": "simultaneous probe around retained best joint command",
            "blocks": metadata["actor_heads"],
        },
        output_path / "joint_agent_spec.json",
    )

    model_kwargs = _model_kwargs(training_config, env, normal_action_noise_cls)
    model = SAC(
        SixHeadSACPolicy,
        env,
        seed=config.get("seed"),
        **model_kwargs,
    )
    eval_episodes = int(training_config["checkpoint_eval_episodes"])
    eval_seed_start = int(training_config["checkpoint_eval_seed_start"])
    eval_seeds = _evaluation_seeds(env_config, eval_episodes, 0, eval_seed_start)
    reference_cache = _make_checkpoint_reference_cache(env_config, eval_seeds, True)
    eval_freq = int(training_config["eval_interval_episodes"]) * int(
        training_config["episode_horizon"]
    )
    learning_starts = int(training_config.get("learning_starts", 0))

    class JointEvalCallback(base_callback_cls):
        def __init__(self):
            super().__init__()
            self.best_score = -np.inf

        def _on_step(self) -> bool:
            if self.n_calls % eval_freq != 0:
                return True
            summary, _ = _evaluate_model(
                self.model,
                env_config,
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
            append_metric_row(output_path / "training_eval.csv", row)
            if self.num_timesteps >= learning_starts and summary["average_gate_fidelity"] > self.best_score:
                self.best_score = float(summary["average_gate_fidelity"])
                best_dir = output_path / "best_policy"
                best_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(str(best_dir / "model"))
                save_json(
                    {
                        "checkpoint_metric": "average_gate_fidelity",
                        "checkpoint_score": self.best_score,
                        **row,
                    },
                    output_path / "best_training_eval.json",
                )
            return True

    model.learn(total_timesteps=int(training_config["total_timesteps"]), callback=JointEvalCallback())
    final_dir = output_path / "final_policy"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_dir / "model"))
    best_path = output_path / "best_policy" / "model.zip"
    if not best_path.exists():
        best_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(best_path.with_suffix("")))

    final_episodes = int(training_config["eval_episodes"])
    final_seed_start = int(training_config["final_eval_seed_start"])
    best_model = SAC.load(str(best_path), device="auto")
    best_summary, best_results = _evaluate_model(
        best_model,
        env_config,
        training_config,
        env_factory,
        final_episodes,
        final_seed_start,
    )
    final_summary, final_results = _evaluate_model(
        model,
        env_config,
        training_config,
        env_factory,
        final_episodes,
        final_seed_start,
    )
    save_json({**best_summary, **_flatten_observation_metadata(metadata)}, output_path / "eval_summary.json")
    save_json(
        {**final_summary, **_flatten_observation_metadata(metadata)},
        output_path / "final_eval_summary.json",
    )
    array_dir = output_path / str(training_config.get("array_output_subdir", "arrays"))
    array_dir.mkdir(parents=True, exist_ok=True)
    for prefix, results in (("", best_results), ("final_", final_results)):
        np.save(array_dir / f"{prefix}eval_average_gate_fidelities.npy", [r["average_gate_fidelity"] for r in results])
        np.save(array_dir / f"{prefix}eval_best_residuals.npy", [r["best_residual"] for r in results])
        np.save(array_dir / f"{prefix}eval_noise_samples.npy", [r["noise_params"] for r in results])
        np.save(array_dir / f"{prefix}eval_target_unitaries.npy", [r["target_unitary"] for r in results])
    env.close()


train_joint_multi_agent = train_joint_six_agent

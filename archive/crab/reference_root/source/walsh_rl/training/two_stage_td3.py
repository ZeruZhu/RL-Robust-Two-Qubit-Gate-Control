"""Two-stage TD3 training for frozen-alpha plus SQ-control experiments."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import numpy as np

from .._compat import EnvBase, spaces
from .. import quantum_ops as qops
from ..config import dump_config, load_config
from ..noise import NoiseSample
from .logging import append_metric_row, save_json
from .sb3 import (
    _array_output_dir,
    _checkpoint_score,
    _configured_episode_horizon,
    _distribution_fields,
    _effective_eval_freq,
    _evaluation_seeds,
    _flatten_observation_metadata,
    _load_sb3_stack,
    _make_checkpoint_reference_cache,
    _model_kwargs,
    _observation_metadata,
    _pulse_time_bins,
    _reference_arrays,
    _rollout_scale_fields,
    _run_analytic_reference_rollouts,
    _set_optimizer_lr,
    _uses_split_actor_critic_lr,
    _with_split_actor_critic_lr,
    make_env,
    normalize_training_config,
)


ALPHA_INDICES_27 = [0, 1, 7, 8, 14, 15, 21, 22]
MID_GAMMA_PHI_INDICES_27 = [9, 10, 11, 12, 16, 17, 18, 19]
ALL_GAMMA_PHI_INDICES_27 = [2, 3, 4, 5, 9, 10, 11, 12, 16, 17, 18, 19, 23, 24, 25, 26]


def _reset_iterative_episode_state(env, source_env, base_coefficients: np.ndarray | None = None) -> None:
    env.current_step = 0
    env._detuning_estimator_history = []
    env._baseline_detuning_sensitivity_cache = {}
    env._toggling_z_basis_cache = {}
    env._basis_alpha_response_cache = {}
    env._basis_action_tangent_cache = {}
    env._residual_generator_cache = None
    env._deterministic_alpha_physical_command = None
    env.target = source_env.target.copy()
    env.target_operator = source_env.target_operator.copy()
    env._direct_cartan_reference_cache = None
    env._kak_exchange_reference_cache = None
    reference_coefficients = getattr(source_env, "reference_coefficients", None)
    if reference_coefficients is None and hasattr(source_env, "_reference_coefficients"):
        reference_coefficients = source_env._reference_coefficients()
    if reference_coefficients is None:
        env._reference_coefficients_override = None
    else:
        reference_coefficients = np.asarray(reference_coefficients, dtype=float)
        expected_shape = (env.num_walsh_modes, env.coefficient_dim)
        reference_coefficients = reference_coefficients[: env.num_walsh_modes]
        if reference_coefficients.shape != expected_shape:
            raise ValueError(
                "synchronized reference coefficients must have shape "
                f"{expected_shape}, got {reference_coefficients.shape}"
            )
        env._reference_coefficients_override = reference_coefficients.copy()
    env.noise_sample = NoiseSample(
        source_env.noise_sample.detuning.copy(),
        source_env.noise_sample.relaxation_rates.copy(),
        source_env.noise_sample.dephasing_rates.copy(),
    )
    coefficients = source_env.base_physical_coefficients if base_coefficients is None else base_coefficients
    env.base_physical_coefficients = np.asarray(coefficients, dtype=float).copy()
    env.physical_coefficients = np.zeros_like(env.base_physical_coefficients)
    env.control_error_coefficients = np.zeros_like(env.base_physical_coefficients)
    env.control_error_multipliers = np.zeros_like(env.base_physical_coefficients)
    if env._is_iterative_sequential_basis():
        env.accumulated_action = np.zeros((env.num_walsh_modes, env.coefficient_dim), dtype=float)
    else:
        env.accumulated_action = np.zeros(env.coefficient_dim, dtype=float)
    env.iterative_action_scales = env._iterative_action_scales()
    env._update_iterative_coefficients()
    if env.use_superoperator:
        env.current_operator = qops.unitary_to_superoperator(env.initial)
    else:
        env.current_operator = env.initial.copy()
    env._propagate()


class CombinedAlphaGammaEnv(EnvBase):
    """Expose gamma/phi actions while injecting actions from a frozen alpha model."""

    metadata = {"render_modes": []}

    def __init__(self, env_config: dict, alpha_model, stage_config: dict, alpha_env_config: dict | None = None):
        super().__init__()
        self.env = make_env(env_config)
        self.alpha_model = alpha_model
        self.alpha_action_dim = int(stage_config["alpha_action_dim"])
        self.gamma_action_dim = int(stage_config["gamma_action_dim"])
        self.combine_mode = str(stage_config["combine_mode"])
        self.alpha_application_mode = str(stage_config.get("alpha_application_mode", "closed_loop"))
        self._alpha_observation_shape = tuple(self.alpha_model.observation_space.shape)
        self.observation_space = self.env.observation_space
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.gamma_action_dim,),
            dtype=np.float32,
        )
        self._last_obs = None
        self.alpha_env = make_env(alpha_env_config) if self.alpha_application_mode == "fixed_rollout" else None
        self._fixed_alpha_actions = None
        self._fixed_alpha_rollout_info = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.alpha_application_mode == "fixed_rollout":
            self._fixed_alpha_actions, self._fixed_alpha_rollout_info = self._rollout_fixed_alpha(seed, options)
        else:
            self._fixed_alpha_actions = None
            self._fixed_alpha_rollout_info = None
        self._last_obs = obs
        return obs, self._augment_info(info, None, None)

    def step(self, action):
        gamma_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if gamma_action.shape != (self.gamma_action_dim,):
            raise ValueError(f"gamma/phi action must have shape {(self.gamma_action_dim,)}, got {gamma_action.shape}")
        if self._last_obs is None:
            raise RuntimeError("call reset before step")

        if self.alpha_application_mode == "fixed_rollout":
            alpha_action = self._fixed_alpha_action_for_current_step()
        else:
            alpha_action, _ = self.alpha_model.predict(self._alpha_observation(self._last_obs), deterministic=True)
            alpha_action = np.clip(np.asarray(alpha_action, dtype=np.float32), -1.0, 1.0).reshape(-1)
        if alpha_action.shape != (self.alpha_action_dim,):
            raise ValueError(f"alpha action must have shape {(self.alpha_action_dim,)}, got {alpha_action.shape}")
        combined_action = self._combine_actions(alpha_action, gamma_action)
        obs, reward, terminated, truncated, info = self.env.step(combined_action)
        self._last_obs = obs
        return obs, reward, terminated, truncated, self._augment_info(info, alpha_action, combined_action)

    def _combine_actions(self, alpha_action: np.ndarray, gamma_action: np.ndarray) -> np.ndarray:
        if self.combine_mode == "tied_alpha_plus_indices":
            return np.concatenate([alpha_action, gamma_action]).astype(np.float32)
        if self.combine_mode == "explicit_alpha_plus_indices":
            return np.concatenate([alpha_action, gamma_action]).astype(np.float32)
        raise ValueError(f"unsupported combine_mode {self.combine_mode!r}")

    def _fixed_alpha_action_for_current_step(self) -> np.ndarray:
        if self._fixed_alpha_actions is None:
            raise RuntimeError("fixed alpha rollout is unavailable; call reset before step")
        index = min(int(getattr(self.env, "current_step", 0)), self._fixed_alpha_actions.shape[0] - 1)
        return self._fixed_alpha_actions[index].astype(np.float32)

    def _rollout_fixed_alpha(self, seed, options) -> tuple[np.ndarray, dict]:
        if self.alpha_env is None:
            raise RuntimeError("fixed alpha rollout requested without alpha_env_config")
        self.alpha_env.reset(seed=seed, options=options)
        self._sync_alpha_env_to_episode()
        obs = self.alpha_env._get_observation()
        sequence = []
        final_info = self.alpha_env._get_info()
        horizon = int(self.env._episode_horizon())
        for _ in range(horizon):
            alpha_action, _ = self.alpha_model.predict(self._alpha_observation(obs), deterministic=True)
            alpha_action = np.clip(np.asarray(alpha_action, dtype=np.float32), -1.0, 1.0).reshape(-1)
            if alpha_action.shape != (self.alpha_action_dim,):
                raise ValueError(
                    f"alpha action must have shape {(self.alpha_action_dim,)}, got {alpha_action.shape}"
                )
            sequence.append(alpha_action.copy())
            obs, _, terminated, truncated, final_info = self.alpha_env.step(alpha_action)
            if terminated or truncated:
                break
        if not sequence:
            sequence.append(np.zeros(self.alpha_action_dim, dtype=np.float32))
        while len(sequence) < horizon:
            sequence.append(sequence[-1].copy())
        return np.asarray(sequence, dtype=np.float32), dict(final_info)

    def _sync_alpha_env_to_episode(self) -> None:
        if self.alpha_env is None:
            return
        _reset_iterative_episode_state(self.alpha_env, self.env)

    def _alpha_observation(self, obs: np.ndarray) -> np.ndarray:
        values = np.asarray(obs, dtype=np.float32)
        if tuple(values.shape) == self._alpha_observation_shape:
            return values
        flat = values.reshape(-1)
        target_size = int(np.prod(self._alpha_observation_shape))
        adapted = np.zeros(target_size, dtype=np.float32)
        copy_size = min(target_size, flat.size)
        adapted[:copy_size] = flat[:copy_size]
        return adapted.reshape(self._alpha_observation_shape)

    @staticmethod
    def _augment_info(info: dict, alpha_action: np.ndarray | None, combined_action: np.ndarray | None) -> dict:
        result = dict(info)
        if alpha_action is not None:
            result["stage2_alpha_policy_action"] = alpha_action.copy()
        if combined_action is not None:
            result["stage2_combined_action"] = combined_action.copy()
        return result

    def close(self):
        close = getattr(self.env, "close", None)
        if close is not None:
            close()
        if self.alpha_env is not None:
            alpha_close = getattr(self.alpha_env, "close", None)
            if alpha_close is not None:
                alpha_close()

    def __getattr__(self, name: str):
        return getattr(self.env, name)


class FixedBasisAlphaEnv(EnvBase):
    """Train one Walsh-basis alpha policy after rolling out earlier fixed bases."""

    metadata = {"render_modes": []}

    def __init__(self, env_config: dict, fixed_model, stage_config: dict, fixed_env_config: dict):
        super().__init__()
        self.env = make_env(env_config)
        self.fixed_env = make_env(fixed_env_config)
        self.fixed_model = fixed_model
        self.train_basis_index = int(stage_config.get("train_basis_index", 1))
        self.fixed_basis_count = int(stage_config.get("fixed_basis_count", self.train_basis_index))
        self.action_dim = int(stage_config.get("basis_action_dim", len(ALPHA_INDICES_27)))
        self.basis_action_mode = str(stage_config.get("basis_action_mode", "incremental"))
        self.reward_mode = str(stage_config.get("stage2_reward_mode", "absolute_log_infidelity"))
        self.endpoint_action_multiplier = stage_config.get("endpoint_action_multiplier")
        self._fixed_observation_shape = tuple(self.fixed_model.observation_space.shape)
        self.observation_space = self.env.observation_space
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
        self._fixed_actions = None
        self._previous_absolute_reward = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._fixed_actions = self._rollout_fixed_basis_actions(seed, options)
        for action in self._fixed_actions:
            obs, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                break
        self._previous_absolute_reward = float(info["reward"])
        return obs, self._augment_info(info, None)

    def step(self, action):
        train_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).reshape(-1)
        if train_action.shape != (self.action_dim,):
            raise ValueError(f"basis alpha action must have shape {(self.action_dim,)}, got {train_action.shape}")
        basis_index = int(getattr(self.env, "_current_iterative_basis_index")())
        if basis_index != self.train_basis_index:
            raise RuntimeError(
                f"FixedBasisAlphaEnv expected to train basis {self.train_basis_index}, "
                f"but underlying env is at basis {basis_index}"
            )
        if self.basis_action_mode == "endpoint":
            obs, reward, terminated, truncated, info = self._step_endpoint(train_action)
        else:
            obs, reward, terminated, truncated, info = self.env.step(train_action)
        reward, info = self._transform_reward(reward, terminated or truncated, info)
        return obs, reward, terminated, truncated, self._augment_info(info, train_action)

    def _step_endpoint(self, train_action: np.ndarray):
        expanded_action = self.env._expand_iterative_action(train_action)
        multiplier = self.endpoint_action_multiplier
        if multiplier is None:
            multiplier = self.env.iterative_steps_per_basis[self.train_basis_index]
        multiplier = float(multiplier)
        if multiplier <= 0.0:
            raise ValueError("staged_training.stage2_endpoint_action_multiplier must be positive")

        indices = self.env.iterative_trainable_indices
        self.env.accumulated_action[self.train_basis_index, indices] = multiplier * expanded_action
        self.env._update_iterative_coefficients()
        info = self.env.evaluate_physical_coefficients(self.env.physical_coefficients)
        obs = self.env._get_observation()
        target_reached = self.env.fidelity >= self.env.terminate_fidelity
        terminated = target_reached or self.env.horizon_end == "terminated"
        truncated = not target_reached and self.env.horizon_end == "truncated"
        info = dict(info)
        info["stage2_endpoint_action_multiplier"] = multiplier
        return obs, float(info["reward"]), terminated, truncated, info

    def _transform_reward(self, absolute_reward: float, episode_done: bool, info: dict) -> tuple[float, dict]:
        absolute_reward = float(absolute_reward)
        if self.reward_mode == "delta_log_infidelity":
            previous = absolute_reward if self._previous_absolute_reward is None else self._previous_absolute_reward
            reward = absolute_reward - previous
        elif self.reward_mode == "terminal_log_infidelity":
            reward = absolute_reward if episode_done else 0.0
        else:
            reward = absolute_reward
        self._previous_absolute_reward = absolute_reward
        result = dict(info)
        result["stage2_absolute_reward"] = absolute_reward
        result["stage2_reward_mode"] = self.reward_mode
        result["stage2_basis_action_mode"] = self.basis_action_mode
        result["reward"] = float(reward)
        return float(reward), result

    def _rollout_fixed_basis_actions(self, seed, options) -> np.ndarray:
        # The train env may receive an m=2 reference-coefficient cache entry,
        # while the fixed basis-0 policy was trained in an m=1 env.  Reset the
        # fixed env without that option, then synchronize target/noise and the
        # compatible basis-0 KAK row explicitly below.
        self.fixed_env.reset(seed=seed)
        fixed_base = self.env.base_physical_coefficients[: self.fixed_env.num_walsh_modes]
        _reset_iterative_episode_state(self.fixed_env, self.env, base_coefficients=fixed_base)
        obs = self.fixed_env._get_observation()
        actions = []
        required_steps = int(np.sum(self.env.iterative_steps_per_basis[: self.fixed_basis_count]))
        for _ in range(required_steps):
            action, _ = self.fixed_model.predict(self._fixed_observation(obs), deterministic=True)
            action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).reshape(-1)
            if action.shape != (self.action_dim,):
                raise ValueError(f"fixed basis action must have shape {(self.action_dim,)}, got {action.shape}")
            actions.append(action.copy())
            obs, _, terminated, truncated, _ = self.fixed_env.step(action)
            if terminated or truncated:
                break
        if not actions:
            actions.append(np.zeros(self.action_dim, dtype=np.float32))
        while len(actions) < required_steps:
            actions.append(actions[-1].copy())
        return np.asarray(actions[:required_steps], dtype=np.float32)

    def _fixed_observation(self, obs: np.ndarray) -> np.ndarray:
        values = np.asarray(obs, dtype=np.float32)
        if tuple(values.shape) == self._fixed_observation_shape:
            return values
        flat = values.reshape(-1)
        target_size = int(np.prod(self._fixed_observation_shape))
        adapted = np.zeros(target_size, dtype=np.float32)
        copy_size = min(target_size, flat.size)
        adapted[:copy_size] = flat[:copy_size]
        return adapted.reshape(self._fixed_observation_shape)

    def _augment_info(self, info: dict, train_action: np.ndarray | None) -> dict:
        result = dict(info)
        if self._fixed_actions is not None:
            result["stage2_fixed_basis_actions"] = self._fixed_actions.copy()
        if train_action is not None:
            result["stage2_train_basis_action"] = train_action.copy()
        return result

    def close(self):
        close = getattr(self.env, "close", None)
        if close is not None:
            close()
        fixed_close = getattr(self.fixed_env, "close", None)
        if fixed_close is not None:
            fixed_close()

    def __getattr__(self, name: str):
        return getattr(self.env, name)


def train_two_stage_td3(config: dict, output_dir: str | Path) -> None:
    algorithms, normal_action_noise_cls, base_callback_cls = _load_sb3_stack()
    from stable_baselines3 import TD3

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    dump_config(config, output_path / "config.yaml")

    stage_spec = _stage_spec(config)
    stage1_config = _build_stage1_config(config, stage_spec)
    stage2_config = _build_stage2_config(config, stage_spec)

    save_json(stage_spec, output_path / "stage_spec.json")
    dump_config(stage1_config, output_path / "stage1_config.yaml")
    dump_config(stage2_config, output_path / "stage2_config.yaml")

    stage2_name = "stage2_basis1_alpha" if stage_spec["control_variant"] == "basis1_alpha" else "stage2_gamma_phi"
    stage2_dir = output_path / stage2_name
    stage1_dir = output_path / "stage1_alpha"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir.mkdir(parents=True, exist_ok=True)

    external_alpha_model_path = _external_alpha_model_path(config)
    if external_alpha_model_path is None:
        _train_stage_model(
            config=stage1_config,
            output_path=stage1_dir,
            algorithms=algorithms,
            normal_action_noise_cls=normal_action_noise_cls,
            base_callback_cls=base_callback_cls,
            policy="MlpPolicy",
            policy_kwargs=None,
            env_factory=lambda: make_env(stage1_config),
        )
        alpha_model_path = _best_or_final_model_path(stage1_dir)
    else:
        alpha_model_path = external_alpha_model_path
        save_json(
            {
                "external_alpha_model_path": str(alpha_model_path),
                "stage1_training_skipped": True,
                "note": "Stage 2 uses this frozen alpha policy; no alpha training was run in this output directory.",
            },
            stage1_dir / "external_alpha_model.json",
        )

    alpha_model_for_stage2 = TD3.load(str(alpha_model_path), device="auto")
    alpha_env_config = _alpha_rollout_env_config(config, stage1_config)
    if stage_spec["control_variant"] == "basis1_alpha":
        stage2_env_factory = lambda: FixedBasisAlphaEnv(
            stage2_config,
            alpha_model_for_stage2,
            stage_spec,
            fixed_env_config=alpha_env_config,
        )
    else:
        stage2_env_factory = lambda: CombinedAlphaGammaEnv(
            stage2_config,
            alpha_model_for_stage2,
            stage_spec,
            alpha_env_config=alpha_env_config,
        )

    stage2_policy = "MlpPolicy"
    stage2_policy_kwargs = None
    if stage_spec["variant"] == "strict_freeze":
        stage2_policy = _make_frozen_trunk_classes()
        stage2_policy_kwargs = {
            "alpha_actor_path": str(alpha_model_path),
            "freeze_trunk": True,
        }
    elif stage_spec["variant"] == "small_trunk":
        stage2_policy_kwargs = copy.deepcopy(
            config.get("staged_training", {}).get(
                "small_trunk_policy_kwargs",
                {"net_arch": {"pi": [128, 128], "qf": [300, 300, 300, 300, 300]}},
            )
        )

    _train_stage_model(
        config=stage2_config,
        output_path=stage2_dir,
        algorithms=algorithms,
        normal_action_noise_cls=normal_action_noise_cls,
        base_callback_cls=base_callback_cls,
        policy=stage2_policy,
        policy_kwargs=stage2_policy_kwargs,
        env_factory=stage2_env_factory,
    )


def _stage_spec(config: dict) -> dict:
    staged = dict(config.get("staged_training", {}))
    variant = str(staged.get("variant", "strict_freeze")).strip().lower().replace("-", "_")
    aliases = {
        "independent_gamma": "independent",
        "independent_gamma_phi": "independent",
        "separate": "independent",
        "separate_gamma": "independent",
        "separate_gamma_phi": "independent",
    }
    variant = aliases.get(variant, variant)
    if variant not in {"strict_freeze", "small_trunk", "independent"}:
        raise ValueError(
            "staged_training.variant must be 'strict_freeze', 'small_trunk', or 'independent'"
        )

    control_variant = str(staged.get("control_variant", "middle_tied")).strip().lower().replace("-", "_")
    aliases = {
        "ts02": "middle_tied",
        "ts02_like": "middle_tied",
        "middle": "middle_tied",
        "sqmid": "middle_tied",
        "middle_free": "middle_free_alpha",
        "sqmid_free": "middle_free_alpha",
        "free_alpha_middle": "middle_free_alpha",
        "free_alpha_sqmid": "middle_free_alpha",
        "untied_all": "untied_all_sq",
        "free_alpha_all_sq": "untied_all_sq",
        "all_sq": "untied_all_sq",
        "basis1": "basis1_alpha",
        "basis_1": "basis1_alpha",
        "basis1_alpha": "basis1_alpha",
        "basis_1_alpha": "basis1_alpha",
        "fixed_basis0_basis1": "basis1_alpha",
    }
    control_variant = aliases.get(control_variant, control_variant)
    if control_variant not in {"middle_tied", "middle_free_alpha", "untied_all_sq", "basis1_alpha"}:
        raise ValueError(
            "staged_training.control_variant must be 'middle_tied', 'middle_free_alpha', "
            "'untied_all_sq', or 'basis1_alpha'"
        )

    if control_variant == "basis1_alpha":
        alpha_dim = len(ALPHA_INDICES_27)
        gamma_indices = []
        combine_mode = "basis1_alpha"
    elif control_variant == "middle_tied":
        alpha_dim = 2
        gamma_indices = MID_GAMMA_PHI_INDICES_27
        combine_mode = "tied_alpha_plus_indices"
    elif control_variant == "middle_free_alpha":
        alpha_dim = len(ALPHA_INDICES_27)
        gamma_indices = MID_GAMMA_PHI_INDICES_27
        combine_mode = "explicit_alpha_plus_indices"
    else:
        alpha_dim = len(ALPHA_INDICES_27)
        gamma_indices = ALL_GAMMA_PHI_INDICES_27
        combine_mode = "explicit_alpha_plus_indices"

    alpha_application_mode = str(staged.get("stage2_alpha_application_mode", "closed_loop"))
    alpha_application_mode = alpha_application_mode.strip().lower().replace("-", "_")
    alpha_application_mode = {
        "dynamic": "closed_loop",
        "policy": "closed_loop",
        "online": "closed_loop",
        "fixed": "fixed_rollout",
        "fixed_alpha": "fixed_rollout",
        "precomputed": "fixed_rollout",
        "precomputed_rollout": "fixed_rollout",
        "rollout": "fixed_rollout",
    }.get(alpha_application_mode, alpha_application_mode)
    if alpha_application_mode not in {"closed_loop", "fixed_rollout"}:
        raise ValueError("staged_training.stage2_alpha_application_mode must be 'closed_loop' or 'fixed_rollout'")

    basis_action_mode = str(staged.get("stage2_basis_action_mode", "incremental"))
    basis_action_mode = basis_action_mode.strip().lower().replace("-", "_")
    basis_action_mode = {
        "direct": "endpoint",
        "final": "endpoint",
        "final_coefficients": "endpoint",
        "one_shot": "endpoint",
        "one_step": "endpoint",
    }.get(basis_action_mode, basis_action_mode)
    if basis_action_mode not in {"incremental", "endpoint"}:
        raise ValueError("staged_training.stage2_basis_action_mode must be 'incremental' or 'endpoint'")

    stage2_reward_mode = str(staged.get("stage2_reward_mode", "absolute_log_infidelity"))
    stage2_reward_mode = stage2_reward_mode.strip().lower().replace("-", "_")
    stage2_reward_mode = {
        "absolute": "absolute_log_infidelity",
        "log_infidelity": "absolute_log_infidelity",
        "delta": "delta_log_infidelity",
        "improvement": "delta_log_infidelity",
        "terminal": "terminal_log_infidelity",
        "final": "terminal_log_infidelity",
    }.get(stage2_reward_mode, stage2_reward_mode)
    if stage2_reward_mode not in {
        "absolute_log_infidelity",
        "delta_log_infidelity",
        "terminal_log_infidelity",
    }:
        raise ValueError(
            "staged_training.stage2_reward_mode must be 'absolute_log_infidelity', "
            "'delta_log_infidelity', or 'terminal_log_infidelity'"
        )

    endpoint_action_multiplier = staged.get("stage2_endpoint_action_multiplier")
    if endpoint_action_multiplier is not None and float(endpoint_action_multiplier) <= 0.0:
        raise ValueError("staged_training.stage2_endpoint_action_multiplier must be positive")

    return {
        "variant": variant,
        "control_variant": control_variant,
        "alpha_indices": ALPHA_INDICES_27,
        "gamma_phi_indices": gamma_indices,
        "alpha_action_dim": alpha_dim,
        "gamma_action_dim": len(gamma_indices),
        "basis_action_dim": alpha_dim,
        "fixed_basis_count": int(staged.get("fixed_basis_count", 1)),
        "train_basis_index": int(staged.get("train_basis_index", 1)),
        "combine_mode": combine_mode,
        "alpha_application_mode": alpha_application_mode,
        "basis_action_mode": basis_action_mode,
        "stage2_reward_mode": stage2_reward_mode,
        "endpoint_action_multiplier": endpoint_action_multiplier,
    }


def _build_stage1_config(config: dict, spec: dict) -> dict:
    result = copy.deepcopy(config)
    staged = result.pop("staged_training", {})
    result["experiment_name"] = f"{result.get('experiment_name', 'two_stage')}_stage1_alpha"
    result["training"] = _stage_training_config(result, staged, "stage1")
    iterative = result.setdefault("iterative_constant", {})
    iterative["trainable_group"] = "alpha_tied" if spec["control_variant"] == "middle_tied" else "alpha"
    iterative.pop("trainable_indices", None)
    iterative["additional_trainable_indices"] = list(spec["gamma_phi_indices"])
    iterative["include_extra_accumulated_action_observation"] = bool(
        staged.get("stage1_include_extra_accumulated_action_observation", True)
    )
    iterative["include_full_kak_observation"] = bool(
        staged.get("stage1_include_full_kak_observation", True)
    )
    if spec["control_variant"] == "untied_all_sq":
        iterative["observe_untied_alpha_accumulated_action"] = True
    _clear_deterministic_alpha_controller(iterative)
    return result


def _build_stage2_config(config: dict, spec: dict) -> dict:
    result = copy.deepcopy(config)
    staged = result.pop("staged_training", {})
    result["experiment_name"] = f"{result.get('experiment_name', 'two_stage')}_stage2_gamma_phi"
    if "stage2_num_walsh_modes" in staged:
        result["num_walsh_modes"] = int(staged["stage2_num_walsh_modes"])
    if "stage2_num_time_bins" in staged:
        result["num_time_bins"] = int(staged["stage2_num_time_bins"])
    result["training"] = _stage_training_config(result, staged, "stage2")
    if spec["control_variant"] == "basis1_alpha" and spec["basis_action_mode"] == "endpoint":
        stage2_episodes = int(staged.get("stage2_episodes", staged.get("stage_episodes", 10000)))
        result["training"]["episode_horizon"] = 1
        result["training"]["total_timesteps"] = stage2_episodes
    if "stage2_zero_init_actor_output" in staged:
        result["training"]["zero_init_actor_output"] = bool(staged["stage2_zero_init_actor_output"])
    if "stage2_episode_horizon" in staged:
        result["training"]["episode_horizon"] = int(staged["stage2_episode_horizon"])
    iterative = result.setdefault("iterative_constant", {})
    iterative["additional_trainable_indices"] = list(spec["gamma_phi_indices"])
    iterative["include_extra_accumulated_action_observation"] = bool(
        staged.get("stage2_include_extra_accumulated_action_observation", True)
    )
    iterative["include_full_kak_observation"] = bool(
        staged.get("stage2_include_full_kak_observation", True)
    )
    if spec["control_variant"] == "basis1_alpha":
        iterative["trainable_group"] = "alpha"
        iterative.pop("trainable_indices", None)
        iterative["additional_trainable_indices"] = []
        iterative["observe_untied_alpha_accumulated_action"] = True
    elif spec["control_variant"] == "middle_tied":
        iterative["trainable_group"] = "alpha_tied_plus_indices"
        iterative.pop("trainable_indices", None)
    else:
        iterative["trainable_group"] = "custom"
        iterative["trainable_indices"] = list(spec["alpha_indices"]) + list(spec["gamma_phi_indices"])
        iterative["observe_untied_alpha_accumulated_action"] = True
    _clear_deterministic_alpha_controller(iterative)
    return result


def _external_alpha_model_path(config: dict) -> Path | None:
    staged = config.get("staged_training", {})
    value = (
        staged.get("external_alpha_model_path")
        or staged.get("alpha_model_path")
        or staged.get("frozen_alpha_model_path")
    )
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"external alpha model does not exist: {path}")
    return path


def _alpha_rollout_env_config(config: dict, stage1_config: dict) -> dict:
    staged = config.get("staged_training", {})
    value = (
        staged.get("external_alpha_config_path")
        or staged.get("alpha_config_path")
        or staged.get("source_alpha_config_path")
    )
    if value is None:
        return copy.deepcopy(stage1_config)
    path = Path(str(value)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"external alpha config does not exist: {path}")
    return load_config(path)


def _stage_training_config(config: dict, staged: dict, stage_name: str) -> dict:
    training = copy.deepcopy(config.get("training", {}))
    horizon = int(staged.get(f"{stage_name}_episode_horizon", _configured_episode_horizon(config)))
    episodes = int(staged.get(f"{stage_name}_episodes", staged.get("stage_episodes", 10000)))
    training["total_timesteps"] = int(episodes * horizon)
    training["episode_horizon"] = horizon
    training["save_final_policy"] = True
    training["save_final_eval"] = True
    return training


def _clear_deterministic_alpha_controller(iterative: dict) -> None:
    for key in [
        "deterministic_alpha_controller",
        "deterministic_alpha_controller_update",
        "deterministic_alpha_controller_gain",
        "deterministic_alpha_controller_clip",
        "base_alpha_controller",
    ]:
        iterative.pop(key, None)


def _train_stage_model(
    config: dict,
    output_path: Path,
    algorithms: dict,
    normal_action_noise_cls,
    base_callback_cls,
    policy,
    policy_kwargs: dict | None,
    env_factory: Callable,
):
    training_config = normalize_training_config(config)
    if training_config["algorithm"] != "td3":
        raise ValueError("two-stage training currently supports TD3 only")
    zero_init_actor_output = bool(training_config.pop("zero_init_actor_output", False))
    env = env_factory()
    observation_metadata = _env_observation_metadata(env)
    save_json(observation_metadata, output_path / "observation_metadata.json")
    model_cls = algorithms["td3"]
    if _uses_split_actor_critic_lr(training_config):
        model_cls = _with_split_actor_critic_lr(model_cls)
    model_kwargs = _model_kwargs(training_config, env, normal_action_noise_cls)
    if policy_kwargs is not None:
        merged_policy_kwargs = copy.deepcopy(model_kwargs.get("policy_kwargs", {}))
        merged_policy_kwargs.update(policy_kwargs)
        model_kwargs["policy_kwargs"] = merged_policy_kwargs
    model = model_cls(
        policy,
        env,
        seed=config.get("seed"),
        **model_kwargs,
    )
    if zero_init_actor_output:
        _zero_init_actor_output(model)
    callback = _make_eval_callback_for_env(
        base_callback_cls,
        config,
        training_config,
        output_path,
        env_factory,
        observation_metadata,
    )
    model.learn(total_timesteps=int(training_config["total_timesteps"]), callback=callback)
    final_policy_dir = output_path / "final_policy"
    final_policy_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(final_policy_dir / "model"))
    best_model_path = output_path / "best_policy" / "model"
    if not best_model_path.with_suffix(".zip").exists():
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(best_model_path))

    best_model = model_cls.load(str(best_model_path), device="auto")
    _save_post_training_eval_for_env(
        best_model,
        config,
        training_config,
        output_path,
        env_factory,
        observation_metadata,
    )
    _save_post_training_eval_for_env(
        model,
        config,
        training_config,
        output_path,
        env_factory,
        observation_metadata,
        prefix="final_",
    )
    env.close()
    return model


def _zero_init_actor_output(model) -> None:
    import torch
    import torch.nn as nn

    def zero_actor(actor) -> None:
        if actor is None or not hasattr(actor, "mu"):
            return
        linear_layers = [module for module in actor.mu.modules() if isinstance(module, nn.Linear)]
        if not linear_layers:
            return
        output_layer = linear_layers[-1]
        with torch.no_grad():
            output_layer.weight.zero_()
            output_layer.bias.zero_()

    zero_actor(getattr(model, "actor", None))
    zero_actor(getattr(model, "actor_target", None))


def _best_or_final_model_path(stage_dir: Path) -> Path:
    best = stage_dir / "best_policy" / "model.zip"
    if best.exists():
        return best
    final = stage_dir / "final_policy" / "model.zip"
    if final.exists():
        return final
    raise FileNotFoundError(f"no saved alpha model found in {stage_dir}")


def _env_observation_metadata(env) -> dict:
    if hasattr(env, "observation_metadata"):
        return env.observation_metadata()
    base = getattr(env, "env", None)
    if base is not None and hasattr(base, "observation_metadata"):
        return base.observation_metadata()
    return {
        "mode": getattr(env, "observation_mode", None),
        "dimension": int(env.observation_space.shape[0]),
        "components": [],
    }


def _make_eval_callback_for_env(
    base_callback_cls,
    config: dict,
    training_config: dict,
    output_dir: Path,
    env_factory: Callable,
    observation_metadata: dict,
):
    eval_freq = _effective_eval_freq(config, training_config)
    if eval_freq <= 0:
        return None

    eval_episodes = int(
        training_config.get(
            "checkpoint_eval_episodes",
            training_config.get("training_eval_episodes", training_config.get("eval_episodes", 1)),
        )
    )
    if bool(training_config.get("checkpoint_reference_cache", False)):
        eval_episodes = int(training_config.get("checkpoint_reference_cache_size", eval_episodes))
    eval_seed_offset = int(training_config.get("eval_seed_offset", 0))
    eval_seed_start = training_config.get(
        "checkpoint_eval_seed_start",
        training_config.get("eval_seed_start"),
    )
    checkpoint_metric = str(training_config.get("checkpoint_metric", "average_gate_fidelity"))
    min_checkpoint_timesteps = int(
        training_config.get("min_checkpoint_timesteps", training_config.get("learning_starts", 0) or 0)
    )
    seeds = _evaluation_seeds(config, eval_episodes, eval_seed_offset, eval_seed_start)
    checkpoint_reference_cache = _make_checkpoint_reference_cache(
        config,
        seeds,
        bool(training_config.get("checkpoint_reference_cache", False)),
    )
    if checkpoint_reference_cache is not None:
        save_json(
            {
                "enabled": True,
                "eval_episodes": eval_episodes,
                "eval_seed_start": eval_seed_start,
                "cached_seeds": checkpoint_reference_cache.seeds,
                "coefficient_shape": list(next(iter(checkpoint_reference_cache.values.values())).shape)
                if checkpoint_reference_cache.values
                else None,
            },
            output_dir / "checkpoint_reference_cache.json",
        )
    checkpoint_include_reference = not bool(
        training_config.get(
            "checkpoint_disable_analytic_reference",
            training_config.get("disable_analytic_reference", False),
        )
    )
    episode_horizon = int(training_config.get("episode_horizon", _configured_episode_horizon(config)))

    class StageEvalCallback(base_callback_cls):
        def __init__(self):
            super().__init__()
            self.best_score = -np.inf

        def _on_step(self) -> bool:
            if self.n_calls % eval_freq != 0:
                return True
            row = _evaluation_summary_row_for_env(
                self.model,
                config,
                eval_episodes,
                eval_seed_offset,
                eval_seed_start,
                total_timesteps=int(self.num_timesteps),
                episode_horizon=episode_horizon,
                env_factory=env_factory,
                observation_metadata=observation_metadata,
                reference_cache=checkpoint_reference_cache,
                include_reference=checkpoint_include_reference,
            )
            append_metric_row(output_dir / "training_eval.csv", row)
            if int(self.num_timesteps) < min_checkpoint_timesteps:
                return True
            score = _checkpoint_score(row, checkpoint_metric)
            if score > self.best_score:
                self.best_score = score
                best_policy_dir = output_dir / "best_policy"
                best_policy_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(str(best_policy_dir / "model"))
                save_json(
                    {
                        "checkpoint_metric": checkpoint_metric,
                        "checkpoint_score": float(score),
                        **row,
                    },
                    output_dir / "best_training_eval.json",
                )
            return True

    return StageEvalCallback()


def _evaluation_summary_row_for_env(
    model,
    config: dict,
    eval_episodes: int,
    eval_seed_offset: int,
    eval_seed_start: int | None,
    total_timesteps: int,
    episode_horizon: int,
    env_factory: Callable,
    observation_metadata: dict,
    reference_cache=None,
    include_reference: bool = True,
) -> dict:
    evaluation = _evaluate_policy_for_env(
        model,
        config,
        eval_episodes,
        eval_seed_offset,
        eval_seed_start,
        env_factory,
        reference_cache=reference_cache,
        include_reference=include_reference,
    )
    final_fidelities = np.array(
        [result["final_info"]["fidelity"] for result in evaluation["episode_results"]], dtype=float
    )
    final_average_gate_fidelities = np.array(
        [result["final_info"]["average_gate_fidelity"] for result in evaluation["episode_results"]],
        dtype=float,
    )
    reference_fidelities, reference_average_gate_fidelities = _reference_arrays(evaluation["reference_results"])
    row = {
        "total_timesteps": total_timesteps,
        "total_episodes": float(total_timesteps) / max(episode_horizon, 1),
        "eval_episodes": eval_episodes,
        "eval_seed_start": int(evaluation["seeds"][0]) if evaluation["seeds"][0] is not None else None,
        "final_fidelity": float(np.mean(final_fidelities)),
        "final_fidelity_std": float(np.std(final_fidelities)),
        "average_gate_fidelity": float(np.mean(final_average_gate_fidelities)),
        "average_gate_fidelity_std": float(np.std(final_average_gate_fidelities)),
        "best_episode_average_gate_fidelity": float(np.max(final_average_gate_fidelities)),
    }
    row.update(_flatten_observation_metadata(observation_metadata))
    row.update(_rollout_scale_fields(evaluation["episode_results"]))
    row.update(_distribution_fields("final_fidelity", final_fidelities))
    row.update(_distribution_fields("average_gate_fidelity", final_average_gate_fidelities))
    if reference_average_gate_fidelities is not None:
        improvements = final_average_gate_fidelities - reference_average_gate_fidelities
        row.update(
            {
                "analytic_final_fidelity": float(np.mean(reference_fidelities)),
                "analytic_final_fidelity_std": float(np.std(reference_fidelities)),
                "analytic_average_gate_fidelity": float(np.mean(reference_average_gate_fidelities)),
                "analytic_average_gate_fidelity_std": float(np.std(reference_average_gate_fidelities)),
                "mean_improvement_over_analytic": float(np.mean(improvements)),
                "median_improvement_over_analytic": float(np.median(improvements)),
                "win_rate_over_analytic": float(np.mean(improvements > 0.0)),
            }
        )
    return row


def _evaluate_policy_for_env(
    model,
    config: dict,
    eval_episodes: int,
    eval_seed_offset: int,
    eval_seed_start: int | None,
    env_factory: Callable,
    reference_cache=None,
    include_reference: bool = True,
) -> dict:
    seeds = _evaluation_seeds(config, eval_episodes, eval_seed_offset, eval_seed_start)
    episode_results = [
        _run_deterministic_rollout_for_env(model, env_factory, seed, reference_cache) for seed in seeds
    ]
    reference_results = _run_analytic_reference_rollouts(config, seeds) if include_reference else None
    return {"episode_results": episode_results, "reference_results": reference_results, "seeds": seeds}


def _run_deterministic_rollout_for_env(model, env_factory: Callable, seed: int | None, reference_cache=None) -> dict:
    env = env_factory()
    reset_options = None
    if reference_cache is not None:
        reference_coefficients = reference_cache.get(seed)
        if reference_coefficients is not None:
            reset_options = {"reference_coefficients": reference_coefficients}
    obs, info = env.reset(seed=seed, options=reset_options)
    actions = []
    accumulated_actions = []
    physical_residuals = []
    control_errors = []
    effective_physical_residuals = []
    rows = [
        {
            "step": info["current_step"],
            "fidelity": info["fidelity"],
            "average_gate_fidelity": info["average_gate_fidelity"],
            "reward": info["reward"],
        }
    ]
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        actions.append(np.asarray(action, dtype=float).copy())
        obs, reward, terminated, truncated, info = env.step(action)
        if info.get("accumulated_action") is not None:
            accumulated_actions.append(np.asarray(info["accumulated_action"], dtype=float).copy())
        if info.get("physical_coefficients") is not None and info.get("base_physical_coefficients") is not None:
            physical_residuals.append(
                (
                    np.asarray(info["physical_coefficients"], dtype=float)
                    - np.asarray(info["base_physical_coefficients"], dtype=float)
                ).copy()
            )
        if info.get("control_error_coefficients") is not None:
            control_errors.append(np.asarray(info["control_error_coefficients"], dtype=float).copy())
        if info.get("effective_physical_coefficients") is not None and info.get("base_physical_coefficients") is not None:
            effective_physical_residuals.append(
                (
                    np.asarray(info["effective_physical_coefficients"], dtype=float)
                    - np.asarray(info["base_physical_coefficients"], dtype=float)
                ).copy()
            )
        rows.append(
            {
                "step": info["current_step"],
                "fidelity": info["fidelity"],
                "average_gate_fidelity": info["average_gate_fidelity"],
                "reward": reward,
            }
        )
    final_info = dict(info)
    if info.get("physical_coefficients") is not None and info.get("base_physical_coefficients") is not None:
        final_info["physical_residual"] = (
            np.asarray(info["physical_coefficients"], dtype=float)
            - np.asarray(info["base_physical_coefficients"], dtype=float)
        )
    if info.get("effective_physical_coefficients") is not None and info.get("base_physical_coefficients") is not None:
        final_info["effective_physical_residual"] = (
            np.asarray(info["effective_physical_coefficients"], dtype=float)
            - np.asarray(info["base_physical_coefficients"], dtype=float)
        )
    env.close()
    return {
        "env": env,
        "rows": rows,
        "final_info": final_info,
        "actions": np.array(actions, dtype=float),
        "accumulated_actions": np.array(accumulated_actions, dtype=float),
        "physical_residuals": np.array(physical_residuals, dtype=float),
        "control_errors": np.array(control_errors, dtype=float),
        "effective_physical_residuals": np.array(effective_physical_residuals, dtype=float),
    }


def _save_post_training_eval_for_env(
    model,
    config: dict,
    training_config: dict,
    output_dir: Path,
    env_factory: Callable,
    observation_metadata: dict,
    prefix: str = "",
) -> None:
    eval_episodes = int(training_config.get("eval_episodes", 1))
    eval_seed_offset = int(training_config.get("eval_seed_offset", 0))
    eval_seed_start = training_config.get("final_eval_seed_start", training_config.get("eval_seed_start"))
    evaluation = _evaluate_policy_for_env(
        model,
        config,
        eval_episodes,
        eval_seed_offset,
        eval_seed_start,
        env_factory,
        include_reference=not bool(training_config.get("disable_analytic_reference", False)),
    )
    episode_results = evaluation["episode_results"]
    final_average_gate_fidelities = np.array(
        [result["final_info"]["average_gate_fidelity"] for result in episode_results], dtype=float
    )
    final_fidelities = np.array(
        [result["final_info"]["fidelity"] for result in episode_results], dtype=float
    )
    final_rewards = np.array([result["final_info"]["reward"] for result in episode_results], dtype=float)
    best_index = int(np.argmax(final_average_gate_fidelities))
    median_index = int(np.argmin(np.abs(final_average_gate_fidelities - np.median(final_average_gate_fidelities))))
    metrics_index = median_index if str(training_config.get("metrics_episode", "best")).lower() == "median" else best_index
    metrics_result = episode_results[metrics_index]
    best_result = episode_results[best_index]
    median_result = episode_results[median_index]
    reference_fidelities, reference_average_gate_fidelities = _reference_arrays(evaluation["reference_results"])
    improvements = None
    if reference_average_gate_fidelities is not None:
        improvements = final_average_gate_fidelities - reference_average_gate_fidelities
    summary = {
        "algorithm": training_config["algorithm"],
        "total_timesteps": int(training_config["total_timesteps"]),
        "eval_episodes": eval_episodes,
        "eval_seed_offset": eval_seed_offset,
        "eval_seed_start": int(evaluation["seeds"][0]) if evaluation["seeds"][0] is not None else None,
        "final_fidelity": float(np.mean(final_fidelities)),
        "final_fidelity_std": float(np.std(final_fidelities)),
        "average_gate_fidelity": float(np.mean(final_average_gate_fidelities)),
        "average_gate_fidelity_std": float(np.std(final_average_gate_fidelities)),
        "best_episode_average_gate_fidelity": float(final_average_gate_fidelities[best_index]),
        "metrics_episode": str(training_config.get("metrics_episode", "best")).lower(),
        "metrics_episode_index": int(metrics_index),
        "metrics_episode_average_gate_fidelity": float(final_average_gate_fidelities[metrics_index]),
        "reward": float(np.mean(final_rewards)),
        "target_gate": config.get("target_gate"),
        "target_sampling": config.get("target_sampling"),
        "noise_observability": config.get("noise_observability", "hidden"),
        "control_model": config.get("control_model", "legacy_exchange_7"),
        "action_mode": config.get("action_mode", "absolute"),
        "observation": observation_metadata,
    }
    summary.update(_flatten_observation_metadata(observation_metadata))
    summary.update(_rollout_scale_fields(episode_results))
    summary.update(_distribution_fields("final_fidelity", final_fidelities))
    summary.update(_distribution_fields("average_gate_fidelity", final_average_gate_fidelities))
    if improvements is not None:
        summary.update(
            {
                "analytic_final_fidelity": float(np.mean(reference_fidelities)),
                "analytic_final_fidelity_std": float(np.std(reference_fidelities)),
                "analytic_average_gate_fidelity": float(np.mean(reference_average_gate_fidelities)),
                "analytic_average_gate_fidelity_std": float(np.std(reference_average_gate_fidelities)),
                "mean_improvement_over_analytic": float(np.mean(improvements)),
                "median_improvement_over_analytic": float(np.median(improvements)),
                "win_rate_over_analytic": float(np.mean(improvements > 0.0)),
            }
        )
    save_json(summary, output_dir / f"{prefix}eval_summary.json")
    compact_outputs = bool(training_config.get("compact_outputs", False))
    if not compact_outputs:
        _write_rollout_rows(output_dir / f"{prefix}metrics.csv", metrics_result["rows"])
        _write_rollout_rows(output_dir / f"{prefix}best_metrics.csv", best_result["rows"])
        _write_rollout_rows(output_dir / f"{prefix}median_metrics.csv", median_result["rows"])
    array_dir = _array_output_dir(output_dir, training_config)
    np.save(array_dir / f"{prefix}pulse_coefficients.npy", metrics_result["final_info"]["physical_coefficients"])
    np.save(array_dir / f"{prefix}best_pulse_coefficients.npy", best_result["final_info"]["physical_coefficients"])
    np.save(array_dir / f"{prefix}median_pulse_coefficients.npy", median_result["final_info"]["physical_coefficients"])
    np.save(
        array_dir / f"{prefix}eval_pulse_coefficients.npy",
        np.array([result["final_info"]["physical_coefficients"] for result in episode_results], dtype=float),
    )
    np.save(array_dir / f"{prefix}pulse_time_bins.npy", _pulse_time_bins(metrics_result["env"]))
    np.save(array_dir / f"{prefix}eval_final_fidelities.npy", final_fidelities)
    np.save(array_dir / f"{prefix}eval_average_gate_fidelities.npy", final_average_gate_fidelities)
    np.save(
        array_dir / f"{prefix}eval_actions.npy",
        np.array([result["actions"] for result in episode_results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}eval_accumulated_actions.npy",
        np.array([result["accumulated_actions"] for result in episode_results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}eval_physical_residuals.npy",
        np.array([result["physical_residuals"] for result in episode_results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}eval_control_errors.npy",
        np.array([result["control_errors"] for result in episode_results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}eval_effective_physical_residuals.npy",
        np.array([result["effective_physical_residuals"] for result in episode_results], dtype=float),
    )
    np.save(array_dir / f"{prefix}eval_seeds.npy", np.array(evaluation["seeds"], dtype=object))


def _write_rollout_rows(path: Path, rows: list[dict]) -> None:
    if path.exists():
        path.unlink()
    for row in rows:
        append_metric_row(path, row)


def _load_source_hidden_modules(alpha_actor_path: str):
    import torch.nn as nn
    from stable_baselines3 import TD3

    source_model = TD3.load(str(alpha_actor_path), device="cpu")
    source_modules = list(source_model.policy.actor.mu.children())
    if len(source_modules) < 2:
        raise ValueError("source alpha actor does not have a separable output head")
    hidden_modules = copy.deepcopy(source_modules[:-2])
    last_dim = None
    for module in reversed(hidden_modules):
        if isinstance(module, nn.Linear):
            last_dim = int(module.out_features)
            break
    if last_dim is None:
        raise ValueError("source alpha actor hidden trunk does not contain a Linear layer")
    return hidden_modules, last_dim


def _adapt_first_linear_input(hidden_modules, features_dim: int):
    import torch
    import torch.nn as nn

    for index, module in enumerate(hidden_modules):
        if not isinstance(module, nn.Linear):
            continue
        if int(module.in_features) == int(features_dim):
            return hidden_modules
        adapted = nn.Linear(int(features_dim), int(module.out_features))
        with torch.no_grad():
            adapted.weight.zero_()
            adapted.bias.copy_(module.bias)
            copy_size = min(int(features_dim), int(module.in_features))
            adapted.weight[:, :copy_size].copy_(module.weight[:, :copy_size])
        hidden_modules[index] = adapted
        return hidden_modules
    return hidden_modules


def _make_frozen_trunk_classes():
    import torch.nn as nn
    from stable_baselines3.td3.policies import Actor, TD3Policy
    from stable_baselines3.common.preprocessing import get_action_dim

    class FrozenTrunkActor(Actor):
        def __init__(self, *args, alpha_actor_path: str, freeze_trunk: bool = True, **kwargs):
            super().__init__(*args, **kwargs)
            hidden_modules, last_dim = _load_source_hidden_modules(alpha_actor_path)
            hidden_modules = _adapt_first_linear_input(hidden_modules, self.features_dim)
            action_dim = get_action_dim(self.action_space)
            head = nn.Linear(last_dim, action_dim)
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)
            self.mu = nn.Sequential(*hidden_modules, head, nn.Tanh())
            if freeze_trunk:
                for module in hidden_modules:
                    for parameter in module.parameters():
                        parameter.requires_grad = False

    class FrozenTrunkPolicy(TD3Policy):
        def __init__(self, *args, alpha_actor_path: str, freeze_trunk: bool = True, **kwargs):
            self._alpha_actor_path = str(alpha_actor_path)
            self._freeze_trunk = bool(freeze_trunk)
            super().__init__(*args, **kwargs)

        def make_actor(self, features_extractor=None):
            actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
            return FrozenTrunkActor(
                **actor_kwargs,
                alpha_actor_path=self._alpha_actor_path,
                freeze_trunk=self._freeze_trunk,
            ).to(self.device)

        def _build(self, lr_schedule):
            super()._build(lr_schedule)
            self.actor.optimizer = self.optimizer_class(
                [parameter for parameter in self.actor.parameters() if parameter.requires_grad],
                lr=lr_schedule(1),
                **self.optimizer_kwargs,
            )

    FrozenTrunkPolicy.__name__ = "FrozenTrunkTD3Policy"
    return FrozenTrunkPolicy

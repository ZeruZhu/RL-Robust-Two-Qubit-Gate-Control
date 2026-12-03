"""Stable-Baselines3 training wrapper for continuous Walsh-control agents."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from .logging import append_metric_row, save_json

SUPPORTED_ALGORITHMS = ("td3", "ddpg", "sac", "ppo")

_DEFAULTS = {
    "td3": {
        "policy": "MlpPolicy",
        "total_timesteps": 10000,
        "learning_rate": 1.0e-3,
        "buffer_size": 100000,
        "learning_starts": 100,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "verbose": 1,
        "action_noise_sigma": 0.10,
    },
    "ddpg": {
        "policy": "MlpPolicy",
        "total_timesteps": 10000,
        "learning_rate": 1.0e-3,
        "buffer_size": 100000,
        "learning_starts": 100,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "verbose": 1,
        "action_noise_sigma": 0.10,
    },
    "sac": {
        "policy": "MlpPolicy",
        "total_timesteps": 10000,
        "learning_rate": 3.0e-4,
        "buffer_size": 100000,
        "learning_starts": 100,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "verbose": 1,
    },
    "ppo": {
        "policy": "MlpPolicy",
        "total_timesteps": 10000,
        "learning_rate": 3.0e-4,
        "n_steps": 256,
        "batch_size": 64,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "verbose": 1,
    },
}


def get_algorithm_name(config: dict) -> str:
    """Return normalized algorithm name, defaulting to TD3."""

    training_config = config.get("training")
    if training_config is None and "ppo" in config:
        training_config = {"algorithm": "ppo", **config["ppo"]}
    training_config = training_config or {}
    algorithm = str(training_config.get("algorithm", "td3")).lower()
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(
            f"unsupported algorithm {algorithm!r}; expected one of {', '.join(SUPPORTED_ALGORITHMS)}"
        )
    return algorithm


def normalize_training_config(config: dict) -> dict:
    """Merge per-algorithm defaults with user-provided training config."""

    algorithm = get_algorithm_name(config)
    training_config = deepcopy(_DEFAULTS[algorithm])
    user_training_config = deepcopy(config.get("training", {}))
    if not user_training_config and algorithm == "ppo" and "ppo" in config:
        user_training_config = deepcopy(config["ppo"])
    user_training_config.pop("algorithm", None)
    training_config.update(user_training_config)
    training_config["algorithm"] = algorithm
    return training_config


def make_env(config: dict):
    from ..envs.single_qubit_env import SingleQubitWalshEnv
    from ..envs.two_qubit_env import TwoQubitWalshEnv

    system = config.get("system", "single_qubit")
    if system == "single_qubit":
        return SingleQubitWalshEnv(config)
    if system == "two_qubit":
        return TwoQubitWalshEnv(config)
    raise ValueError(f"unsupported system {system!r}")


def _env_observation_metadata(env) -> dict:
    if hasattr(env, "observation_metadata"):
        return env.observation_metadata()
    return {
        "mode": getattr(env, "observation_mode", None),
        "dimension": int(env.observation_space.shape[0]),
        "components": [],
    }


def _observation_metadata(config: dict) -> dict:
    return _env_observation_metadata(make_env(config))


def _flatten_observation_metadata(metadata: dict) -> dict:
    components = metadata.get("components", [])
    return {
        "observation_dim": int(metadata.get("dimension", 0)),
        "observation_mode_logged": metadata.get("mode"),
        "observation_components": ";".join(
            f"{component.get('name')}:{int(component.get('dim', 0))}" for component in components
        ),
    }


def _load_sb3_stack():
    try:
        from stable_baselines3 import DDPG, PPO, SAC, TD3
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.noise import NormalActionNoise
    except ImportError as exc:  # pragma: no cover - depends on HPC modules/env.
        raise RuntimeError(
            "RL training requires stable-baselines3, torch, and gymnasium. "
            "Load or create the approved Seawulf Python environment, then run "
            "this script from an sbatch job rather than the login node."
        ) from exc
    return {"td3": TD3, "ddpg": DDPG, "sac": SAC, "ppo": PPO}, NormalActionNoise, BaseCallback


def _with_split_actor_critic_lr(base_cls):
    """Return an SB3 algorithm class that supports fixed actor/critic LRs."""

    class SplitActorCriticLR(base_cls):
        def __init__(self, *args, actor_lr: float | None = None, critic_lr: float | None = None, **kwargs):
            self._walsh_actor_lr = None if actor_lr is None else float(actor_lr)
            self._walsh_critic_lr = None if critic_lr is None else float(critic_lr)
            super().__init__(*args, **kwargs)

        def _update_learning_rate(self, optimizers) -> None:
            if self._walsh_actor_lr is None and self._walsh_critic_lr is None:
                return super()._update_learning_rate(optimizers)
            if self._walsh_actor_lr is None or self._walsh_critic_lr is None:
                raise ValueError("actor_lr and critic_lr must be provided together")

            self.logger.record("train/learning_rate", self._walsh_critic_lr)
            self.logger.record("train/actor_learning_rate", self._walsh_actor_lr)
            self.logger.record("train/critic_learning_rate", self._walsh_critic_lr)
            _set_optimizer_lr(self.actor.optimizer, self._walsh_actor_lr)
            _set_optimizer_lr(self.critic.optimizer, self._walsh_critic_lr)

    SplitActorCriticLR.__name__ = f"SplitActorCriticLR{base_cls.__name__}"
    return SplitActorCriticLR


def _set_optimizer_lr(optimizer, learning_rate: float) -> None:
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate


def _uses_split_actor_critic_lr(training_config: dict) -> bool:
    has_actor_lr = "actor_lr" in training_config
    has_critic_lr = "critic_lr" in training_config
    if has_actor_lr != has_critic_lr:
        raise ValueError("actor_lr and critic_lr must be provided together")
    return bool(has_actor_lr and has_critic_lr)


def _model_kwargs(training_config: dict, env, normal_action_noise_cls) -> dict:
    algorithm = training_config["algorithm"]
    excluded = {
        "algorithm",
        "policy",
        "total_timesteps",
        "action_noise_sigma",
        "actor_lr",
        "critic_lr",
        "eval_episodes",
        "eval_freq",
        "eval_interval_episodes",
        "eval_seed_offset",
        "eval_seed_start",
        "checkpoint_eval_episodes",
        "checkpoint_eval_seed_start",
        "checkpoint_reference_cache",
        "checkpoint_reference_cache_size",
        "checkpoint_disable_analytic_reference",
        "final_eval_seed_start",
        "episode_horizon",
        "training_eval_episodes",
        "checkpoint_metric",
        "min_checkpoint_timesteps",
        "disable_analytic_reference",
        "metrics_episode",
        "step_profile_episodes",
        "step_profile_seed_offset",
        "step_profile_seed_start",
        "save_final_policy",
        "save_final_eval",
        "array_output_subdir",
        "npy_output_subdir",
        "compact_outputs",
    }
    kwargs = {key: value for key, value in training_config.items() if key not in excluded}
    if _uses_split_actor_critic_lr(training_config):
        if algorithm not in {"td3", "ddpg"}:
            raise ValueError("actor_lr/critic_lr split is only supported for TD3 and DDPG")
        kwargs["actor_lr"] = float(training_config["actor_lr"])
        kwargs["critic_lr"] = float(training_config["critic_lr"])
    if algorithm in {"td3", "ddpg"}:
        sigma = float(training_config.get("action_noise_sigma", 0.10))
        action_dim = int(np.prod(env.action_space.shape))
        kwargs["action_noise"] = normal_action_noise_cls(
            mean=np.zeros(action_dim),
            sigma=sigma * np.ones(action_dim),
        )
    return kwargs


def train_sb3(config: dict, output_dir: str):
    algorithms, normal_action_noise_cls, base_callback_cls = _load_sb3_stack()
    training_config = normalize_training_config(config)
    algorithm = training_config["algorithm"]
    output_path = Path(output_dir)
    env = make_env(config)
    observation_metadata = _env_observation_metadata(env)
    save_json(observation_metadata, output_path / "observation_metadata.json")
    model_cls = algorithms[algorithm]
    if _uses_split_actor_critic_lr(training_config):
        model_cls = _with_split_actor_critic_lr(model_cls)
    model = model_cls(
        training_config["policy"],
        env,
        seed=config.get("seed"),
        **_model_kwargs(training_config, env, normal_action_noise_cls),
    )
    callback = _make_eval_callback(base_callback_cls, config, training_config, output_path)
    model.learn(total_timesteps=int(training_config["total_timesteps"]), callback=callback)
    if bool(training_config.get("save_final_policy", True)):
        final_policy_dir = output_path / "final_policy"
        final_policy_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(final_policy_dir / "model"))

    best_model_path = output_path / "best_policy" / "model"
    if not best_model_path.with_suffix(".zip").exists():
        best_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(best_model_path))

    best_model = model_cls.load(str(best_model_path))
    _save_post_training_eval(best_model, config, training_config, output_path)
    if bool(training_config.get("save_final_eval", True)):
        _save_post_training_eval(model, config, training_config, output_path, prefix="final_")
    return model


def _save_post_training_eval(
    model,
    config: dict,
    training_config: dict,
    output_dir: Path,
    prefix: str = "",
) -> None:
    eval_episodes = int(training_config.get("eval_episodes", 1))
    eval_seed_offset = int(training_config.get("eval_seed_offset", 0))
    eval_seed_start = training_config.get("final_eval_seed_start", training_config.get("eval_seed_start"))
    evaluation = _evaluate_policy_and_reference(
        model, config, eval_episodes, eval_seed_offset, eval_seed_start
    )
    episode_results = evaluation["episode_results"]
    reference_results = evaluation["reference_results"]
    seeds = evaluation["seeds"]

    final_average_gate_fidelities = np.array(
        [result["final_info"]["average_gate_fidelity"] for result in episode_results], dtype=float
    )
    best_index = int(np.argmax(final_average_gate_fidelities))
    median_index = _closest_index(final_average_gate_fidelities, float(np.median(final_average_gate_fidelities)))
    metrics_episode = str(training_config.get("metrics_episode", "best")).strip().lower()
    if metrics_episode not in {"best", "median"}:
        raise ValueError("training.metrics_episode must be 'best' or 'median'")
    metrics_index = median_index if metrics_episode == "median" else best_index
    best_result = episode_results[best_index]
    median_result = episode_results[median_index]
    metrics_result = episode_results[metrics_index]

    final_fidelities = np.array(
        [result["final_info"]["fidelity"] for result in episode_results], dtype=float
    )
    final_rewards = np.array(
        [result["final_info"]["reward"] for result in episode_results], dtype=float
    )
    reference_fidelities, reference_average_gate_fidelities = _reference_arrays(reference_results)
    improvements = None
    if reference_average_gate_fidelities is not None:
        improvements = final_average_gate_fidelities - reference_average_gate_fidelities
    observation_metadata = _observation_metadata(config)
    array_dir = _array_output_dir(output_dir, training_config)
    compact_outputs = bool(training_config.get("compact_outputs", False))
    summary = {
        "algorithm": training_config["algorithm"],
        "total_timesteps": int(training_config["total_timesteps"]),
        "eval_episodes": eval_episodes,
        "eval_freq": int(training_config.get("eval_freq", 0) or 0),
        "effective_eval_freq": _effective_eval_freq(config, training_config),
        "eval_interval_episodes": (
            None
            if training_config.get("eval_interval_episodes") is None
            else int(training_config["eval_interval_episodes"])
        ),
        "checkpoint_eval_episodes": int(
            training_config.get(
                "checkpoint_eval_episodes",
                training_config.get("training_eval_episodes", eval_episodes),
            )
        ),
        "eval_seed_offset": eval_seed_offset,
        "eval_seed_start": int(seeds[0]) if seeds and seeds[0] is not None else None,
        "min_checkpoint_timesteps": int(
            training_config.get("min_checkpoint_timesteps", training_config.get("learning_starts", 0) or 0)
        ),
        "final_fidelity": float(np.mean(final_fidelities)),
        "final_fidelity_std": float(np.std(final_fidelities)),
        "average_gate_fidelity": float(np.mean(final_average_gate_fidelities)),
        "average_gate_fidelity_std": float(np.std(final_average_gate_fidelities)),
        "best_episode_average_gate_fidelity": float(final_average_gate_fidelities[best_index]),
        "metrics_episode": metrics_episode,
        "metrics_episode_index": int(metrics_index),
        "metrics_episode_average_gate_fidelity": float(final_average_gate_fidelities[metrics_index]),
        "reward": float(np.mean(final_rewards)),
        "target_gate": config.get("target_gate"),
        "target_sampling": config.get("target_sampling"),
        "initial_gate": config.get("initial_gate", "I"),
        "noise_observability": config.get("noise_observability", "hidden"),
        "horizon_end": config.get("horizon_end", "terminated"),
        "control_model": config.get("control_model", "legacy_exchange_7"),
        "action_mode": config.get("action_mode", "absolute"),
        "num_walsh_modes": config.get("num_walsh_modes"),
        "num_time_bins": config.get("num_time_bins"),
        "walsh_order": config.get("walsh_order", "sequency"),
        "observation": observation_metadata,
    }
    summary.update(_flatten_observation_metadata(observation_metadata))
    summary.update(_rollout_scale_fields(episode_results))
    summary.update(_distribution_fields("final_fidelity", final_fidelities))
    summary.update(_distribution_fields("average_gate_fidelity", final_average_gate_fidelities))
    if config.get("action_mode") == "iterative_constant":
        iterative_steps = _configured_iterative_steps_value(config)
        summary.update(
            {
                "iterative_steps": iterative_steps,
                "iterative_steps_per_basis": _configured_iterative_steps_per_basis(config),
                "iterative_episode_horizon": _configured_episode_horizon(config),
                "iterative_basis_update_mode": config.get("iterative_constant", {}).get(
                    "basis_update_mode",
                    config.get("iterative_constant", {}).get("basis_mode", "single"),
                ),
                "iterative_base_mode": config.get("iterative_constant", {}).get("base_mode", "zero"),
                "iterative_scale_mode": config.get("iterative_constant", {}).get("scale_mode", "uniform"),
                "iterative_alpha_scale": config.get("iterative_constant", {}).get("alpha_scale"),
                "iterative_alpha_scales": config.get("iterative_constant", {}).get("alpha_scales"),
                "iterative_include_step_index": bool(
                    config.get("iterative_constant", {}).get("include_step_index", False)
                ),
                "iterative_include_basis_index": bool(
                    config.get("iterative_constant", {}).get("include_basis_index", False)
                ),
                "iterative_include_basis_step_index": bool(
                    config.get("iterative_constant", {}).get("include_basis_step_index", False)
                ),
                "iterative_observe_all_basis_accumulated_action": bool(
                    config.get("iterative_constant", {}).get("observe_all_basis_accumulated_action", False)
                ),
                "iterative_trainable_group": config.get("iterative_constant", {}).get("trainable_group", "all"),
                "iterative_trainable_indices": config.get("iterative_constant", {}).get("trainable_indices"),
            }
        )
    if reference_average_gate_fidelities is not None and improvements is not None:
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
    if not prefix:
        best_eval_path = output_dir / "best_training_eval.json"
        if best_eval_path.exists():
            summary["selected_checkpoint"] = "best_policy"
            summary["selected_checkpoint_metadata"] = _load_json(best_eval_path)
        else:
            summary["selected_checkpoint"] = "final_policy"
    else:
        summary["selected_checkpoint"] = "final_policy"

    step_profile_episodes = int(training_config.get("step_profile_episodes", 0) or 0)
    if step_profile_episodes > 0:
        step_profile_summary = _save_step_profile(
            model,
            config,
            step_profile_episodes,
            int(training_config.get("step_profile_seed_offset", eval_seed_offset)),
            training_config.get("step_profile_seed_start", eval_seed_start),
            output_dir,
            prefix,
            array_dir,
        )
        summary.update(step_profile_summary)

    save_json(summary, output_dir / f"{prefix}eval_summary.json")
    if not compact_outputs:
        _write_rollout_rows(output_dir / f"{prefix}metrics.csv", metrics_result["rows"])
        _write_rollout_rows(output_dir / f"{prefix}best_metrics.csv", best_result["rows"])
        _write_rollout_rows(output_dir / f"{prefix}median_metrics.csv", median_result["rows"])
    np.save(array_dir / f"{prefix}pulse_coefficients.npy", metrics_result["final_info"]["physical_coefficients"])
    np.save(array_dir / f"{prefix}best_pulse_coefficients.npy", best_result["final_info"]["physical_coefficients"])
    np.save(array_dir / f"{prefix}median_pulse_coefficients.npy", median_result["final_info"]["physical_coefficients"])
    np.save(
        array_dir / f"{prefix}eval_pulse_coefficients.npy",
        np.array([result["final_info"]["physical_coefficients"] for result in episode_results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}pulse_time_bins.npy",
        _pulse_time_bins(metrics_result["env"]),
    )
    np.save(array_dir / f"{prefix}final_operator.npy", metrics_result["env"].current_operator)
    np.save(array_dir / f"{prefix}fidelity_curve.npy", np.array([row["fidelity"] for row in metrics_result["rows"]], dtype=float))
    np.save(array_dir / f"{prefix}reward_curve.npy", np.array([row["reward"] for row in metrics_result["rows"]], dtype=float))
    np.save(array_dir / f"{prefix}eval_final_fidelities.npy", final_fidelities)
    np.save(array_dir / f"{prefix}eval_average_gate_fidelities.npy", final_average_gate_fidelities)
    np.save(array_dir / f"{prefix}noise_samples.npy", np.array([result["final_info"]["noise_params"] for result in episode_results]))
    np.save(
        array_dir / f"{prefix}target_unitaries.npy",
        np.array([result["final_info"]["target_unitary"] for result in episode_results], dtype=np.complex128),
    )
    np.save(
        array_dir / f"{prefix}initial_unitaries.npy",
        np.array([result["final_info"]["initial_unitary"] for result in episode_results], dtype=np.complex128),
    )
    np.save(array_dir / f"{prefix}eval_seeds.npy", np.array(seeds, dtype=object))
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
    if reference_average_gate_fidelities is not None and improvements is not None:
        np.save(array_dir / f"{prefix}eval_analytic_final_fidelities.npy", reference_fidelities)
        np.save(array_dir / f"{prefix}eval_analytic_average_gate_fidelities.npy", reference_average_gate_fidelities)
        np.save(array_dir / f"{prefix}eval_average_gate_fidelity_improvements.npy", improvements)


def _array_output_dir(output_dir: Path, training_config: dict) -> Path:
    subdir = training_config.get("array_output_subdir", training_config.get("npy_output_subdir"))
    if subdir in {None, ""}:
        return output_dir
    path = output_dir / str(subdir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pulse_time_bins(env) -> np.ndarray:
    if getattr(env, "control_model", None) == "direct_cartan_15":
        return np.linspace(0.0, env.final_time, 3 * env.num_time_bins + 1)
    if getattr(env, "control_model", None) in {"kak_exchange_27", "kak_exchange_detuning_33", "kak_exchange_33"}:
        return np.linspace(0.0, env.final_time, 7 * env.num_time_bins + 1)
    return np.linspace(0.0, env.final_time, env.num_time_bins + 1)


def _closest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - float(target))))


def _distribution_fields(prefix: str, values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_p05": float(np.percentile(values, 5)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_median": float(np.percentile(values, 50)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_frac_ge_0p98": float(np.mean(values >= 0.98)),
        f"{prefix}_frac_ge_0p99": float(np.mean(values >= 0.99)),
    }


def _rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(np.square(values))))


def _abs_max(values: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(values, dtype=float))))


def _concat_rollout_arrays(results: list[dict], key: str) -> np.ndarray | None:
    arrays = []
    for result in results:
        if key not in result:
            continue
        values = np.asarray(result[key], dtype=float)
        if values.size:
            arrays.append(values.reshape(-1))
    if not arrays:
        return None
    return np.concatenate(arrays)


def _concat_final_info_arrays(results: list[dict], key: str) -> np.ndarray | None:
    arrays = []
    for result in results:
        value = result["final_info"].get(key)
        if value is None:
            continue
        values = np.asarray(value, dtype=float)
        if values.size:
            arrays.append(values.reshape(-1))
    if not arrays:
        return None
    return np.concatenate(arrays)


def _alpha_indices_for_coeff_dim(coeff_dim: int) -> np.ndarray:
    if int(coeff_dim) == 27:
        return np.array([0, 1, 7, 8, 14, 15, 21, 22], dtype=int)
    return np.array([0, 3, 9, 12], dtype=int)


def _concat_alpha_residual_arrays(results: list[dict], key: str) -> np.ndarray | None:
    arrays = []
    for result in results:
        source = result.get(key)
        if source is None:
            source = result["final_info"].get(key)
        if source is None:
            continue
        values = np.asarray(source, dtype=float)
        alpha_indices = _alpha_indices_for_coeff_dim(values.shape[-1])
        if values.shape[-1] <= int(np.max(alpha_indices)):
            continue
        arrays.append(np.take(values, alpha_indices, axis=-1).reshape(-1))
    if not arrays:
        return None
    return np.concatenate(arrays)


def _rollout_scale_fields(results: list[dict]) -> dict:
    fields = {}
    arrays = {
        "action": _concat_rollout_arrays(results, "actions"),
        "accumulated_action": _concat_rollout_arrays(results, "accumulated_actions"),
        "final_accumulated_action": _concat_final_info_arrays(results, "accumulated_action"),
        "alpha_accumulated_action": _concat_alpha_residual_arrays(results, "accumulated_actions"),
        "final_alpha_accumulated_action": _concat_alpha_residual_arrays(results, "accumulated_action"),
        "physical_residual": _concat_rollout_arrays(results, "physical_residuals"),
        "final_physical_residual": _concat_final_info_arrays(results, "physical_residual"),
        "alpha_physical_residual": _concat_alpha_residual_arrays(results, "physical_residuals"),
        "final_alpha_physical_residual": _concat_alpha_residual_arrays(results, "physical_residual"),
        "control_error": _concat_rollout_arrays(results, "control_errors"),
        "final_control_error": _concat_final_info_arrays(results, "control_error_coefficients"),
        "effective_physical_residual": _concat_rollout_arrays(results, "effective_physical_residuals"),
        "final_effective_physical_residual": _concat_final_info_arrays(
            results, "effective_physical_residual"
        ),
    }
    for name, values in arrays.items():
        if values is None:
            continue
        fields[f"{name}_rms"] = _rms(values)
        fields[f"{name}_abs_max"] = _abs_max(values)
    return fields


def _write_rollout_rows(path: Path, rows: list[dict]) -> None:
    if path.exists():
        path.unlink()
    for row in rows:
        append_metric_row(path, row)


def _normalize_iterative_basis_mode(config: dict) -> str:
    iterative_config = config.get("iterative_constant", {})
    mode = str(iterative_config.get("basis_update_mode", iterative_config.get("basis_mode", "single")))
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
    return aliases.get(mode, mode)


def _configured_episode_horizon(config: dict) -> int:
    action_mode = str(config.get("action_mode", "absolute")).strip().lower().replace("-", "_")
    if action_mode in {"iterative", "iterative_constant_bias", "constant_bias_tuning", "constant_walsh"}:
        action_mode = "iterative_constant"
    if action_mode != "iterative_constant":
        return int(config.get("num_walsh_modes", 1))

    if _normalize_iterative_basis_mode(config) == "sequential":
        return int(sum(_configured_iterative_steps_per_basis(config)))
    steps = _configured_iterative_steps_per_basis(config)
    return int(steps[0])


def _configured_iterative_steps_value(config: dict):
    iterative_config = config.get("iterative_constant", {})
    return iterative_config.get(
        "steps_per_basis",
        iterative_config.get(
            "basis_steps",
            iterative_config.get(
                "steps",
                config.get("iteration_steps", config.get("iterative_steps", config.get("num_walsh_modes", 1))),
            ),
        ),
    )


def _configured_iterative_steps_per_basis(config: dict) -> list[int]:
    value = _configured_iterative_steps_value(config)
    num_modes = int(config.get("num_walsh_modes", 1))
    values = np.asarray(value, dtype=int)
    if values.ndim == 0:
        steps = int(values)
        if steps <= 0:
            raise ValueError("iterative_constant steps must be positive")
        return [steps] * num_modes
    values = values.reshape(-1)
    if values.size != num_modes:
        raise ValueError(
            "iterative_constant.steps_per_basis must be a scalar or have length num_walsh_modes "
            f"({num_modes})"
        )
    if np.any(values <= 0):
        raise ValueError("iterative_constant steps must be positive")
    return [int(value) for value in values]


def _effective_eval_freq(config: dict, training_config: dict) -> int:
    if training_config.get("eval_interval_episodes") is not None:
        episode_horizon = int(training_config.get("episode_horizon", _configured_episode_horizon(config)))
        return int(training_config["eval_interval_episodes"]) * episode_horizon
    return int(training_config.get("eval_freq", 0) or 0)


def _make_eval_callback(base_callback_cls, config: dict, training_config: dict, output_dir: Path):
    eval_freq = _effective_eval_freq(config, training_config)
    episode_horizon = _configured_episode_horizon(config)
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
    checkpoint_metric = str(training_config.get("checkpoint_metric", "mean_improvement_over_analytic"))
    min_checkpoint_timesteps = int(
        training_config.get("min_checkpoint_timesteps", training_config.get("learning_starts", 0) or 0)
    )
    checkpoint_reference_cache = _make_checkpoint_reference_cache(
        config,
        _evaluation_seeds(config, eval_episodes, eval_seed_offset, eval_seed_start),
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

    class WalshEvalCallback(base_callback_cls):
        def __init__(self):
            super().__init__()
            self.best_score = -np.inf

        def _on_step(self) -> bool:
            if self.n_calls % eval_freq != 0:
                return True
            row = _evaluation_summary_row(
                self.model,
                config,
                eval_episodes,
                eval_seed_offset,
                eval_seed_start,
                total_timesteps=int(self.num_timesteps),
                episode_horizon=episode_horizon,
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
                metadata = {
                    "checkpoint_metric": checkpoint_metric,
                    "checkpoint_score": float(score),
                    **row,
                }
                save_json(metadata, output_dir / "best_training_eval.json")
            return True

    return WalshEvalCallback()


class _CheckpointReferenceCache:
    def __init__(self, values: dict[int, np.ndarray]):
        self.values = {int(seed): np.asarray(value, dtype=float).copy() for seed, value in values.items()}
        self.seeds = sorted(self.values)

    def get(self, seed: int | None) -> np.ndarray | None:
        if seed is None:
            return None
        value = self.values.get(int(seed))
        return None if value is None else value.copy()


def _make_checkpoint_reference_cache(
    config: dict,
    seeds: list[int | None],
    enabled: bool,
) -> _CheckpointReferenceCache | None:
    if not enabled:
        return None
    if config.get("system", "single_qubit") != "two_qubit":
        return None
    if config.get("control_model") not in {
        "direct_cartan_15",
        "kak_exchange_27",
        "kak_exchange_detuning_33",
        "kak_exchange_33",
    }:
        return None

    from ..baselines.two_qubit_kak import analytic_two_qubit_coefficients
    from .. import quantum_ops as qops

    initial = _load_two_qubit_gate(config.get("initial_gate", "II"), qops)
    target_sampling = _two_qubit_target_sampling(config)
    fixed_target = None
    if target_sampling is None:
        fixed_target = _load_two_qubit_gate(config.get("target_gate", "CZ"), qops)

    values = {}
    for seed in seeds:
        if seed is None:
            continue
        if target_sampling is None:
            target = fixed_target.copy()
        else:
            target = qops.haar_su(4, np.random.default_rng(int(seed)))
        values[int(seed)] = analytic_two_qubit_coefficients(config, target=target, initial=initial)
    return _CheckpointReferenceCache(values)


def _load_two_qubit_gate(gate_name: str | np.ndarray, qops_module) -> np.ndarray:
    if isinstance(gate_name, str):
        return qops_module.gate_by_name(gate_name)
    return np.asarray(gate_name, dtype=np.complex128)


def _two_qubit_target_sampling(config: dict) -> str | None:
    target_gate = config.get("target_gate", "CZ")
    target_sampling = config.get("target_sampling")
    if target_sampling is not None:
        mode = str(target_sampling).lower()
    elif isinstance(target_gate, str) and target_gate.lower() in {"random_su4", "haar_su4"}:
        mode = "haar_su4"
    else:
        return None
    if mode not in {"haar_su4", "random_su4"}:
        raise ValueError("two-qubit target_sampling must be 'haar_su4' or omitted")
    return "haar_su4"


def _checkpoint_score(row: dict, checkpoint_metric: str) -> float:
    if checkpoint_metric in row:
        return float(row[checkpoint_metric])
    if checkpoint_metric in {"average_gate_fidelity", "mean_improvement_over_analytic"}:
        return float(row["average_gate_fidelity"])
    raise ValueError(
        f"checkpoint_metric {checkpoint_metric!r} is not available in evaluation row; "
        f"available metrics: {', '.join(sorted(row))}"
    )


def _load_json(path: Path) -> dict:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _evaluation_summary_row(
    model,
    config: dict,
    eval_episodes: int,
    eval_seed_offset: int,
    eval_seed_start: int | None,
    total_timesteps: int,
    episode_horizon: int | None = None,
    reference_cache=None,
    include_reference: bool = True,
) -> dict:
    evaluation = _evaluate_policy_and_reference(
        model,
        config,
        eval_episodes,
        eval_seed_offset,
        eval_seed_start,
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
    observation_metadata = _observation_metadata(config)
    row = {
        "total_timesteps": total_timesteps,
        "total_episodes": (
            None if episode_horizon is None or episode_horizon <= 0 else float(total_timesteps) / episode_horizon
        ),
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


def _evaluate_policy_and_reference(
    model,
    config: dict,
    eval_episodes: int,
    eval_seed_offset: int,
    eval_seed_start: int | None = None,
    reference_cache=None,
    include_reference: bool = True,
) -> dict:
    seeds = _evaluation_seeds(config, eval_episodes, eval_seed_offset, eval_seed_start)
    episode_results = [_run_deterministic_rollout(model, config, seed, reference_cache) for seed in seeds]
    reference_results = _run_analytic_reference_rollouts(config, seeds) if include_reference else None
    return {"episode_results": episode_results, "reference_results": reference_results, "seeds": seeds}


def _evaluation_seeds(
    config: dict,
    eval_episodes: int,
    eval_seed_offset: int,
    eval_seed_start: int | None = None,
) -> list[int | None]:
    if eval_seed_start is not None:
        first_seed = int(eval_seed_start)
        return [first_seed + episode_index for episode_index in range(eval_episodes)]
    base_seed = config.get("seed")
    if base_seed is None:
        return [None for _ in range(eval_episodes)]
    first_seed = int(base_seed) + int(eval_seed_offset)
    return [first_seed + episode_index for episode_index in range(eval_episodes)]


def _run_analytic_reference_rollouts(config: dict, seeds: list[int | None]) -> list[dict] | None:
    if bool(config.get("disable_analytic_reference", False)):
        return None
    if bool(config.get("training", {}).get("disable_analytic_reference", False)):
        return None
    system = config.get("system", "single_qubit")
    if system == "single_qubit":
        from ..baselines.single_qubit_analytic import analytic_single_qubit_coefficients

        results = []
        for seed in seeds:
            env = make_env(config)
            env.reset(seed=seed)
            coefficients = analytic_single_qubit_coefficients(config, target=env.target, initial=env.initial)
            results.append(env.evaluate_physical_coefficients(coefficients))
        return results
    if system == "two_qubit" and config.get("control_model") in {
        "direct_cartan_15",
        "kak_exchange_27",
        "kak_exchange_detuning_33",
        "kak_exchange_33",
    }:
        from ..baselines.two_qubit_kak import analytic_two_qubit_coefficients

        results = []
        for seed in seeds:
            env = make_env(config)
            env.reset(seed=seed)
            coefficients = analytic_two_qubit_coefficients(config, target=env.target, initial=env.initial)
            results.append(env.evaluate_physical_coefficients(coefficients))
        return results
    return None


def _reference_arrays(reference_results: list[dict] | None):
    if reference_results is None:
        return None, None
    reference_fidelities = np.array([result["fidelity"] for result in reference_results], dtype=float)
    reference_average_gate_fidelities = np.array(
        [result["average_gate_fidelity"] for result in reference_results],
        dtype=float,
    )
    return reference_fidelities, reference_average_gate_fidelities


def _run_deterministic_rollout(model, config: dict, seed: int | None, reference_cache=None) -> dict:
    env = make_env(config)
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


def _save_step_profile(
    model,
    config: dict,
    episodes: int,
    seed_offset: int,
    seed_start: int | None,
    output_dir: Path,
    prefix: str = "",
    array_dir: Path | None = None,
) -> dict:
    if array_dir is None:
        array_dir = output_dir
    seeds = _evaluation_seeds(config, episodes, seed_offset, seed_start)
    results = [_run_deterministic_rollout(model, config, seed) for seed in seeds]
    grouped: dict[int, dict[str, list[float]]] = {}
    for result in results:
        for row in result["rows"]:
            step = int(row["step"])
            grouped.setdefault(
                step,
                {
                    "fidelity": [],
                    "average_gate_fidelity": [],
                    "reward": [],
                },
            )
            grouped[step]["fidelity"].append(float(row["fidelity"]))
            grouped[step]["average_gate_fidelity"].append(float(row["average_gate_fidelity"]))
            grouped[step]["reward"].append(float(row["reward"]))

    profile_rows = []
    for step in sorted(grouped):
        values = grouped[step]
        row = {
            "step": step,
            "episodes": len(values["fidelity"]),
            "fidelity": float(np.mean(values["fidelity"])),
            "fidelity_std": float(np.std(values["fidelity"])),
            "average_gate_fidelity": float(np.mean(values["average_gate_fidelity"])),
            "average_gate_fidelity_std": float(np.std(values["average_gate_fidelity"])),
            "reward": float(np.mean(values["reward"])),
            "reward_std": float(np.std(values["reward"])),
        }
        profile_rows.append(row)
        append_metric_row(output_dir / f"{prefix}step_profile.csv", row)

    np.save(
        array_dir / f"{prefix}step_profile_fidelities.npy",
        np.array([[row["fidelity"] for row in result["rows"]] for result in results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}step_profile_average_gate_fidelities.npy",
        np.array([[row["average_gate_fidelity"] for row in result["rows"]] for result in results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}step_profile_final_accumulated_actions.npy",
        np.array([result["final_info"].get("accumulated_action") for result in results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}step_profile_final_pulse_coefficients.npy",
        np.array([result["final_info"]["physical_coefficients"] for result in results], dtype=float),
    )
    np.save(
        array_dir / f"{prefix}step_profile_noise_samples.npy",
        np.array([result["final_info"]["noise_params"] for result in results], dtype=float),
    )
    np.save(array_dir / f"{prefix}step_profile_seeds.npy", np.array(seeds, dtype=object))
    return {
        "step_profile_episodes": episodes,
        "step_profile_seed_start": int(seeds[0]) if seeds and seeds[0] is not None else None,
        "step_profile_steps": len(profile_rows),
    }

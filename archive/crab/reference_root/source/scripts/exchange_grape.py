#!/usr/bin/env python
"""Exact-gradient GRAPE for the deployed seven-segment exchange pulse."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
import scipy.linalg as la
import yaml

PROJECT = Path(__file__).resolve().parents[2]
if (PROJECT / "walsh_rl").is_dir():
    sys.path.insert(0, str(PROJECT))

from walsh_rl import quantum_ops as qops
from walsh_rl.controls import TwoQubitControlBounds
from walsh_rl.fidelity_only_controls import (
    KAK_EXCHANGE_ALPHA_INDICES as ALPHA,
    KAK_EXCHANGE_EXCHANGE_INDICES as EXCHANGE,
    LOCAL_GAMMA_INDICES as GAMMA,
    LOCAL_PHASE_INDICES as PHASE,
)
from walsh_rl.noise import NoiseSample, two_qubit_jump_ops

SEGMENTS = ("sq1", "tq1", "sq2", "tq2", "sq3", "tq3", "sq4")
CONTROL_NAMES = ("alpha_1", "x_1", "y_1", "alpha_2", "x_2", "y_2", "g_xx_yy")
H_CONTROLS = np.array([
    qops.Z1, qops.X1, qops.Y1, qops.Z2, qops.X2, qops.Y2, qops.EXCHANGE_XX_YY,
])
D_L = np.array([qops.liouvillian(h, []) for h in H_CONTROLS])
TRACE_FIELDS = (
    "iteration", "average_gate_fidelity", "process_trace_fidelity", "infidelity",
    "objective_average_gate_fidelity", "objective_noise_std", "accepted",
    "step_size", "gradient_norm", "objective_evaluations", "gradient_evaluations",
    "optimization_noise_propagations", "evaluation_noise_propagations", "wall_seconds",
)


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def gaussian_ensemble(std: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    if std < 0 or order < 1:
        raise ValueError("nonnegative noise std and positive quadrature order required")
    nodes, weights = hermgauss(order)
    nodes = np.sqrt(2.0) * std * nodes
    a, b = np.meshgrid(nodes, nodes, indexing="ij")
    return np.column_stack([a.ravel(), b.ravel()]), np.outer(weights, weights).ravel() / np.pi


class PulseMap:
    """Repeat the deployed two-coefficient feasible set over sub-bin pairs."""

    def __init__(self, base: np.ndarray, env_config: dict, bins: int):
        if bins not in (14, 140):
            raise ValueError("the benchmark supports 14 or 140 total bins")
        if np.asarray(base).shape != (2, 27):
            raise ValueError("expected cached KAK coefficients with shape (2, 27)")
        self.base = np.asarray(base, dtype=float)
        self.pairs = bins // 14
        self.bins = bins
        self.shape = (self.pairs, 2, 27)
        self.bins_per_segment = 2 * self.pairs
        settings = env_config["fidelity_only_eight_agent"]
        self.scales = np.array(
            [settings["alpha_bound"]] * 8 + [settings["g_bound"]] * 3
            + [settings["xy_bound"]] * 16, dtype=float,
        )
        self.base_x = self.base[:, GAMMA] * np.cos(self.base[:, PHASE])
        self.base_y = self.base[:, GAMMA] * np.sin(self.base[:, PHASE])
        bounds = TwoQubitControlBounds.from_config(
            env_config.get("control_bounds", {}), env_config["segment_time"]
        )
        self.gamma_limits = np.maximum(bounds.gamma_max, np.abs(self.base[:, GAMMA]))
        self.slot_indices = []
        for segment in range(7):
            for half in range(2):
                for pair in range(self.pairs):
                    self.slot_indices.append((segment, half, pair))
        self.segment_labels = np.repeat(np.array(SEGMENTS), self.bins_per_segment)

    def _coefficients(self, z: np.ndarray):
        z = np.asarray(z, dtype=float).reshape(self.shape)
        if np.any(~np.isfinite(z)) or np.max(np.abs(z)) > 1 + 1e-12:
            raise ValueError("normalized commands outside [-1,1]")
        command = z * self.scales
        alpha = self.base[None, :, ALPHA] + command[..., :8]
        exchange = self.base[None, :, EXCHANGE] + command[..., 8:11]
        raw_xy = np.stack([
            self.base_x[None] + command[..., 11:19],
            self.base_y[None] + command[..., 19:27],
        ], axis=-1)
        norm = la.norm(raw_xy, axis=-1)
        ratio = np.minimum(1.0, self.gamma_limits[None] / np.maximum(norm, 1e-300))
        xy = raw_xy * ratio[..., None]
        return alpha, exchange, xy, raw_xy, norm, ratio

    def physical(self, z: np.ndarray) -> np.ndarray:
        alpha, exchange, xy, _, _, _ = self._coefficients(z)
        pulse = np.zeros((self.bins, 7))
        for slot, (segment, half, pair) in enumerate(self.slot_indices):
            weights = np.array([1.0, 1.0 if half == 0 else -1.0])
            if segment % 2 == 0:
                local = segment // 2
                for qubit in range(2):
                    index = 2 * local + qubit
                    offset = 3 * qubit
                    pulse[slot, offset] = weights @ alpha[pair, :, index]
                    pulse[slot, offset + 1:offset + 3] = weights @ xy[pair, :, index]
            else:
                pulse[slot, 6] = weights @ exchange[pair, :, segment // 2]
        return pulse

    def pullback(self, z: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        _, _, _, raw, norm, ratio = self._coefficients(z)
        result = np.zeros(self.shape)
        xy_gradient = np.zeros_like(raw)
        for slot, (segment, half, pair) in enumerate(self.slot_indices):
            weights = np.array([1.0, 1.0 if half == 0 else -1.0])
            if segment % 2 == 0:
                local = segment // 2
                for qubit in range(2):
                    index = 2 * local + qubit
                    offset = 3 * qubit
                    result[pair, :, index] += weights * gradient[slot, offset]
                    xy_gradient[pair, :, index] += weights[:, None] * gradient[slot, offset+1:offset+3]
            else:
                result[pair, :, 8 + segment // 2] += weights * gradient[slot, 6]
        direction = raw / np.maximum(norm[..., None], 1e-300)
        clipped_gradient = ratio[..., None] * (
            xy_gradient - direction * np.sum(direction * xy_gradient, axis=-1, keepdims=True)
        )
        # The radial map is nonsmooth exactly on its circle; use the interior
        # derivative there and the tangent derivative strictly outside.
        xy_gradient = np.where((ratio < 1.0)[..., None], clipped_gradient, xy_gradient)
        result[..., 11:19] = xy_gradient[..., 0]
        result[..., 19:27] = xy_gradient[..., 1]
        return result * self.scales


class Dynamics:
    def __init__(self, env_config: dict, target: np.ndarray, bins: int):
        if env_config["control_model"] != "kak_exchange_27":
            raise ValueError("current benchmark requires kak_exchange_27")
        if env_config["noise"].get("kak_exchange_detuning_segments") != "all":
            raise ValueError("detuning must act in all seven segments")
        if env_config["initial_gate"].lower() != "ii":
            raise ValueError("current benchmark starts from identity")
        self.total_time = 7 * float(env_config["segment_time"])
        self.dt = self.total_time / bins
        noise = env_config["noise"]
        sample = NoiseSample(np.zeros(2), np.array(noise["relaxation_rates"], dtype=float), np.array(noise["dephasing_rates"], dtype=float))
        self.dissipator = qops.liouvillian(np.zeros((4, 4)), two_qubit_jump_ops(sample))
        self.target_super = qops.unitary_to_superoperator(target)
        self.propagations = 0

    def channel(self, pulse: np.ndarray, detuning: np.ndarray):
        generators = self.dt * (
            self.dissipator[None] + np.einsum("nc,cab->nab", pulse, D_L)
            + detuning[0] * D_L[0] + detuning[1] * D_L[3]
        )
        propagators = [la.expm(a) for a in generators]
        prefixes = [np.eye(16, dtype=complex)]
        for p in propagators:
            prefixes.append(p @ prefixes[-1])
        self.propagations += 1
        return generators, propagators, prefixes

    def score(self, channel: np.ndarray) -> float:
        overlap = np.trace(self.target_super.conj().T @ channel)
        if abs(overlap.imag) > 1e-8 or overlap.real < -1e-8:
            raise FloatingPointError("nonphysical process overlap")
        score = float((overlap.real + 4.0) / 20.0)
        if not np.isfinite(score) or score < 0.2 - 1e-9 or score > 1 + 1e-9:
            raise FloatingPointError("invalid average gate fidelity")
        return score

    def objective(self, pulse: np.ndarray, detunings: np.ndarray, weights: np.ndarray, *, gradient: bool):
        values = np.empty(len(weights))
        total_gradient = np.zeros_like(pulse)
        for member, (detuning, weight) in enumerate(zip(detunings, weights)):
            generators, propagators, prefixes = self.channel(pulse, detuning)
            values[member] = self.score(prefixes[-1])
            if not gradient:
                continue
            suffix = np.eye(16, dtype=complex)
            for slot in range(len(pulse)-1, -1, -1):
                # Under the bilinear trace pairing, D exp_A is self-adjoint.
                # One Frechet derivative per slot yields all control gradients.
                m = prefixes[slot] @ self.target_super.conj().T @ suffix
                adjoint = la.expm_frechet(generators[slot], m, compute_expm=False)
                total_gradient[slot] += weight * self.dt / 20.0 * np.einsum(
                    "ab,cba->c", adjoint, D_L
                ).real
                suffix = suffix @ propagators[slot]
        mean = float(weights @ values)
        std = float(np.sqrt(weights @ (values - mean)**2))
        return mean, std, total_gradient


def optimize(
    mapping: PulseMap, dynamics: Dynamics, method: str, test_detuning: np.ndarray,
    settings: dict, *, initial: np.ndarray | None = None, callback=None,
):
    z = np.zeros(mapping.shape) if initial is None else np.array(initial).reshape(mapping.shape)
    if method == "oracle":
        detunings, weights = np.array([test_detuning]), np.ones(1)
    elif method == "robust":
        detunings, weights = gaussian_ensemble(settings["detuning_std"], settings["robust_quadrature_order"])
    else:
        raise ValueError("method must be oracle or robust")
    moment, variance = np.zeros_like(z), np.zeros_like(z)
    beta1, beta2 = 0.9, 0.999
    learning_rate = float(settings.get("learning_rate", 0.05))
    iterations = int(settings["iterations"])
    objective_calls = gradient_calls = optimization_solves = evaluation_solves = 0
    start = time.perf_counter()
    rows = []

    def objective(candidate, gradient):
        nonlocal objective_calls, gradient_calls, optimization_solves
        objective_calls += 1
        gradient_calls += int(gradient)
        optimization_solves += len(weights)
        return dynamics.objective(mapping.physical(candidate), detunings, weights, gradient=gradient)

    def record(iteration, mean, std, accepted, step_size, gradient_norm):
        nonlocal evaluation_solves
        if method == "oracle":
            evaluated = mean
        else:
            # The evaluator is downstream of optimization and never selects a pulse.
            evaluated, _, _ = dynamics.objective(
                mapping.physical(z), np.array([test_detuning]), np.ones(1), gradient=False
            )
            evaluation_solves += 1
        row = dict(zip(TRACE_FIELDS, [
            iteration, evaluated, (5*evaluated-1)/4, 1-evaluated, mean, std,
            int(accepted), step_size, gradient_norm, objective_calls, gradient_calls,
            optimization_solves, evaluation_solves, time.perf_counter()-start,
        ]))
        rows.append(row)
        if callback is not None:
            callback(row)

    mean, std, _ = objective(z, False)
    record(0, mean, std, False, 0.0, 0.0)
    for iteration in range(1, iterations + 1):
        mean, std, physical_gradient = objective(z, True)
        gradient = mapping.pullback(z, physical_gradient)
        if not np.all(np.isfinite(gradient)):
            raise FloatingPointError("nonfinite GRAPE gradient")
        moment = beta1 * moment + (1-beta1) * gradient
        variance = beta2 * variance + (1-beta2) * gradient**2
        denominator = np.sqrt(variance / (1-beta2**iteration)) + 1e-12
        direction = (moment / (1-beta1**iteration)) / denominator
        direction /= max(1.0, float(np.max(np.abs(direction))))
        displacement = np.clip(z + learning_rate*direction, -1, 1) - z
        if float(np.sum(gradient * displacement)) <= 0:
            direction = gradient / denominator
            direction /= max(1.0, float(np.max(np.abs(direction))))
        accepted = False
        step_size = learning_rate
        for _ in range(int(settings.get("max_backtracks", 16))):
            candidate = np.clip(z + step_size * direction, -1, 1)
            gain = float(np.sum(gradient * (candidate-z)))
            if gain <= 0:
                break
            candidate_mean, candidate_std, _ = objective(candidate, False)
            if candidate_mean >= mean + 1e-4 * gain:
                z, mean, std = candidate, candidate_mean, candidate_std
                accepted = True
                break
            step_size *= 0.5
        record(iteration, mean, std, accepted, step_size if accepted else 0.0, float(la.norm(gradient)))
    return z, rows


def run_sample(task: tuple) -> dict:
    index, context, config, fingerprint = task
    settings, env_config = config["grape"], config["env_config"]
    seed = int(context["seed"])
    directory = Path(config["output_dir"]) / "samples" / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    final_path = directory / "eval_result.json"
    if final_path.exists():
        result = json.loads(final_path.read_text())
        if result["config_fingerprint"] != fingerprint:
            raise ValueError("cannot resume a sample with a different configuration")
        return result
    mapping = PulseMap(context["analytic_coefficients"], env_config, settings["num_time_bins"])
    dynamics = Dynamics(env_config, context["target"], settings["num_time_bins"])
    with (directory / "iteration_fidelity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_FIELDS)
        writer.writeheader()

        def callback(row):
            writer.writerow(row)
            handle.flush()

        z, rows = optimize(mapping, dynamics, settings["method"], context["noise"][:2], settings, callback=callback)
    initial_error = abs(rows[0]["average_gate_fidelity"] - float(context["analytic_agf"]))
    if initial_error > 1e-9:
        raise AssertionError(f"KAK evaluation does not match RL cache: {initial_error}")
    pulse = mapping.physical(z)
    _, _, prefixes = dynamics.channel(pulse, context["noise"][:2])
    independently_evaluated = qops.average_gate_fidelity_from_process_trace(
        qops.process_trace_fidelity(dynamics.target_super, prefixes[-1]), 4
    )
    if abs(independently_evaluated - rows[-1]["average_gate_fidelity"]) > 1e-10:
        raise AssertionError("final pulse replay mismatch")
    np.savez_compressed(
        directory / "final_pulse.npz", normalized_commands=z,
        physical_timebin_controls=pulse, initial_timebin_controls=mapping.physical(np.zeros(mapping.shape)),
        target=context["target"], noise=context["noise"],
        analytic_coefficients=context["analytic_coefficients"],
        final_superoperator=prefixes[-1], segment_labels=mapping.segment_labels,
        control_names=np.array(CONTROL_NAMES),
        bin_edges_seconds=np.linspace(0, dynamics.total_time, mapping.bins+1),
    )
    result = {
        "episode": index, "seed": seed, "method": settings["method"],
        "num_time_bins": mapping.bins, "iterations": settings["iterations"],
        "detuning_1": float(context["noise"][0]), "detuning_2": float(context["noise"][1]),
        "analytic_average_gate_fidelity": float(context["analytic_agf"]),
        "average_gate_fidelity": independently_evaluated,
        "process_trace_fidelity": (5*independently_evaluated-1)/4,
        "infidelity": 1-independently_evaluated,
        "objective_average_gate_fidelity": rows[-1]["objective_average_gate_fidelity"],
        "objective_noise_std": rows[-1]["objective_noise_std"],
        "rl_cycle5_average_gate_fidelity": float(context["rl_agf"]),
        "accepted_updates": sum(row["accepted"] for row in rows),
        "objective_evaluations": rows[-1]["objective_evaluations"],
        "gradient_evaluations": rows[-1]["gradient_evaluations"],
        "optimization_noise_propagations": rows[-1]["optimization_noise_propagations"],
        "evaluation_noise_propagations": rows[-1]["evaluation_noise_propagations"] + 1,
        "max_normalized_command": float(np.max(np.abs(z))),
        "wall_seconds": rows[-1]["wall_seconds"],
        "status": "completed_300_iterations" if settings["iterations"] == 300 else "completed",
        "config_fingerprint": fingerprint,
    }
    save_json(final_path, result)
    return result


def aggregate(config: dict, results: list[dict], failures: list[dict]) -> None:
    directory = Path(config["output_dir"])
    requested = int(config["grape"]["eval_episodes"])
    summary = {
        "method": config["grape"]["method"], "requested_episodes": requested,
        "eval_episodes": len(results), "failed_episodes": len(failures),
        "complete": len(results) + len(failures) == requested,
        "all_successful": len(results) == requested,
        "std_definition": "population std across independent target/noise contexts (ddof=0)",
        "evaluation_scope": "one frozen held-out detuning pair per target; robust ensemble is separate",
        "iteration_count": config["grape"]["iterations"],
        "num_time_bins": config["grape"]["num_time_bins"], "total_time_seconds": 210e-9,
        "failures": failures,
    }
    if results:
        results = sorted(results, key=lambda row: row["episode"])
        write_csv(directory / "eval_results.csv", results)
        traces = []
        for result in results:
            path = directory / "samples" / f"seed{result['seed']}" / "iteration_fidelity.csv"
            with path.open() as handle:
                trace = list(csv.DictReader(handle))
            if len(trace) != config["grape"]["iterations"] + 1:
                raise ValueError("completed sample has an incomplete trace")
            traces.append(trace)
        stats = []
        for iteration in range(config["grape"]["iterations"]+1):
            row = {"iteration": iteration, "n_samples": len(results)}
            for field in ["average_gate_fidelity", "infidelity", "objective_average_gate_fidelity", "objective_noise_std"]:
                values = np.array([float(trace[iteration][field]) for trace in traces])
                row[field + "_mean"] = float(values.mean())
                row[field + "_std"] = float(values.std())
                row[field + "_sem"] = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
            stats.append(row)
        write_csv(directory / "iteration_summary.csv", stats)
        for field in ["average_gate_fidelity", "process_trace_fidelity", "analytic_average_gate_fidelity", "objective_average_gate_fidelity", "rl_cycle5_average_gate_fidelity", "wall_seconds"]:
            values = np.array([result[field] for result in results])
            summary[field] = float(values.mean())
            summary[field + "_std"] = float(values.std())
        difference = np.array([result["average_gate_fidelity"]-result["rl_cycle5_average_gate_fidelity"] for result in results])
        summary["paired_grape_minus_rl_mean"] = float(difference.mean())
        summary["paired_grape_minus_rl_std"] = float(difference.std())
        summary["paired_win_rate_vs_rl"] = float(np.mean(difference > 1e-10))
        summary["paired_tie_rate_vs_rl"] = float(np.mean(np.abs(difference) <= 1e-10))
    save_json(directory / "eval_summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    settings = config["grape"]
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with np.load(config["context_file"], allow_pickle=False) as cached:
        contexts = [dict(
            seed=int(cached["seeds"][index]), target=cached["targets"][index],
            noise=cached["noise"][index], analytic_coefficients=cached["analytic_coefficients"][index],
            analytic_agf=float(cached["analytic_agfs"][index]), rl_agf=float(cached["rl_agfs"][index]),
        ) for index in range(settings["eval_episodes"])]
    if settings["method"] == "robust":
        nodes, weights = gaussian_ensemble(settings["detuning_std"], settings["robust_quadrature_order"])
        save_json(output / "robust_ensemble.json", {
            "rule": "tensor Gauss-Hermite quadrature for independent Gaussian detuning",
            "order_per_qubit": settings["robust_quadrature_order"],
            "detunings": nodes.tolist(), "weights": weights.tolist(),
            "test_detuning_used_in_optimization": False,
        })
    workers = min(int(config["workers"]), int(os.environ.get("SLURM_CPUS_PER_TASK", config["workers"])))
    print(json.dumps({"method":settings["method"], "bins":settings["num_time_bins"], "samples":len(contexts), "iterations":settings["iterations"], "workers":workers}), flush=True)
    results, failures = [], []
    aggregate(config, results, failures)
    tasks = [(index, context, config, fingerprint) for index, context in enumerate(contexts)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_sample, task): task[0] for task in tasks}
        for future in as_completed(futures):
            index = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"completed {len(results)}/{len(contexts)} seed={result['seed']} F_avg={result['average_gate_fidelity']:.10f}", flush=True)
            except Exception as exc:
                import traceback
                failures.append({"episode":index, "error":repr(exc), "traceback":traceback.format_exc()})
                print(f"FAILED episode={index}: {exc!r}", flush=True)
            if len(results)+len(failures) == 1 or (len(results)+len(failures)) % max(1, workers) == 0:
                aggregate(config, results, failures)
    aggregate(config, results, failures)
    if failures:
        raise SystemExit(f"{len(failures)} samples failed; see eval_summary.json")


if __name__ == "__main__":
    main()

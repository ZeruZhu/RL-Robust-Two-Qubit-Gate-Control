#!/usr/bin/env python
"""Continuous Fourier CRAB with the frozen seven-segment exchange dynamics."""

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
import traceback

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
PROJECT = next(parent for parent in HERE.parents if (parent / "walsh_rl").is_dir())
sys.path.insert(0, str(PROJECT))

from exchange_grape import (  # noqa: E402
    ALPHA, EXCHANGE, GAMMA, PHASE, D_L, SEGMENTS, CONTROL_NAMES,
    Dynamics, PulseMap, gaussian_ensemble, save_json, write_csv, qops,
)

PAULIS = [np.kron(a, b) for a in (qops.I2, qops.X, qops.Y, qops.Z)
          for b in (qops.I2, qops.X, qops.Y, qops.Z)]
PTM_BASIS = np.column_stack([p.reshape(-1, order="F") / 2 for p in PAULIS])


def real_ptm(matrix):
    transformed = PTM_BASIS.conj().T @ matrix @ PTM_BASIS
    if np.max(np.abs(transformed.imag)) > 1e-7:
        raise ValueError("generator/channel is not real in the Hermitian Pauli basis")
    return np.ascontiguousarray(transformed.real)


PTM_CONTROLS = np.array([real_ptm(generator) for generator in D_L])


class FourierPulse:
    """Analytically bounded Fourier corrections, with no time-point clipping."""

    def __init__(self, base, env_config, basis_size, basis_seed, context_seed):
        self.reference = PulseMap(base, env_config, 140)
        if np.max(np.abs(np.asarray(base)[1])) > 1e-12:
            raise ValueError("this benchmark requires the constant cached KAK initializer")
        self.k = int(basis_size)
        if self.k < 1:
            raise ValueError("basis_size must be positive")
        self.shape = (27, 1 + 2 * self.k)
        self.dimension = int(np.prod(self.shape))
        self.scales = self.reference.scales
        self.base = np.concatenate((base[0, ALPHA], base[0, EXCHANGE],
                                    self.reference.base_x[0], self.reference.base_y[0]))
        # Draw each channel separately so K=2 is nested exactly inside K=4.
        shifts = np.array([np.random.default_rng(np.random.SeedSequence(
            [int(basis_seed), int(context_seed), channel])).uniform(-0.5, 0.5, self.k)
            for channel in range(27)])
        self.omega = 2 * np.pi * np.arange(1, self.k + 1)[None] * (1 + shifts)
        self.cos_half = np.abs(np.cos(self.omega / 4))
        self.sin_half = np.abs(np.sin(self.omega / 4))

    def pair_envelopes(self, coefficients):
        radius = np.hypot(coefficients[:, 1:1+self.k], coefficients[:, 1+self.k:])
        return np.sum(radius * self.cos_half, axis=1), np.sum(radius * self.sin_half, axis=1)

    def project(self, theta):
        coefficients = np.asarray(theta, dtype=float).reshape(self.shape).copy()
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("nonfinite Fourier coefficients")
        even, odd = self.pair_envelopes(coefficients)
        factors = np.maximum(1.0, np.maximum(np.abs(coefficients[:, 0]) + even, odd))
        coefficients /= factors[:, None]
        even, odd = self.pair_envelopes(coefficients)
        x, y = np.arange(11, 19), np.arange(19, 27)
        dc = np.column_stack((coefficients[x, 0], coefficients[y, 0])) * self.scales[x, None]
        oscillation = np.column_stack((even[x], even[y])) * self.scales[x, None]
        baseline = np.column_stack((self.base[x], self.base[y]))
        odd_bound = np.hypot(odd[x], odd[y]) * self.scales[x]
        limits = self.reference.gamma_limits
        upper = np.minimum(1.0, limits[1] / np.maximum(odd_bound, 1e-300))

        def feasible(scale):
            bound = np.linalg.norm(np.abs(baseline + scale[:, None]*dc)
                                   + scale[:, None]*oscillation, axis=1)
            return bound <= limits[0]

        valid = feasible(upper)
        low = np.where(valid, upper, 0.0)
        high = upper.copy()
        # Convex envelope sublevel sets intersect each ray in an interval.
        for _ in range(48):
            mid = (low + high) / 2
            good = feasible(mid)
            low = np.where(good, mid, low)
            high = np.where(good, high, mid)
        scale = np.where(valid, upper, low)
        coefficients[x] *= scale[:, None]
        coefficients[y] *= scale[:, None]
        return coefficients

    def initial_simplex(self, step=0.05, inward_fraction=0.02):
        anchor = np.zeros(self.shape)
        anchor[11:, 0] = -inward_fraction * self.base[11:] / self.scales[11:]
        simplex = np.zeros((self.dimension + 1, self.dimension))
        simplex[1:] = anchor.ravel() + step*np.eye(self.dimension)
        if np.linalg.matrix_rank(simplex[1:]) != self.dimension:
            raise ValueError("initial simplex is rank deficient")
        return simplex

    def channel_values(self, coefficients, times):
        times = np.asarray(times)
        phases = times[..., None, None] * self.omega
        residual = coefficients[:, 0] + np.sum(
            coefficients[:, 1:1+self.k]*np.sin(phases)
            + coefficients[:, 1+self.k:]*np.cos(phases), axis=-1)
        return self.base + residual*self.scales

    @staticmethod
    def segment_channels(segment):
        if segment % 2:
            return np.array([8 + segment//2]), np.array([6])
        local = segment//2
        indices = np.array([2*local, 11+2*local, 19+2*local,
                            2*local+1, 12+2*local, 20+2*local])
        return indices, np.arange(6)

    def physical(self, coefficients, segment, times):
        values = self.channel_values(coefficients, times)
        output = np.zeros(values.shape[:-1] + (7,))
        channels, controls = self.segment_channels(segment)
        output[..., controls] = values[..., channels]
        return output


class ContinuousDynamics:
    def __init__(self, env_config, target, pulse, settings):
        reference = Dynamics(env_config, target, 140)
        self.pulse = pulse
        self.segment_time = float(env_config["segment_time"])
        self.dissipator = real_ptm(reference.dissipator)
        self.target = real_ptm(reference.target_super)
        self.rtol = float(settings.get("rtol", 1e-8))
        self.atol = float(settings.get("atol", 1e-10))
        self.points_per_period = float(settings.get("points_per_period", 8))
        self.propagations = 0
        self.rhs_calls = 0

    def channels(self, coefficients, detunings):
        detunings = np.asarray(detunings, dtype=float).reshape(-1, 2)
        count = len(detunings)
        state = np.broadcast_to(np.eye(16), (count, 16, 16)).copy()
        drift = self.segment_time * (self.dissipator[None]
            + detunings[:, 0, None, None]*PTM_CONTROLS[0]
            + detunings[:, 1, None, None]*PTM_CONTROLS[3])
        for segment in range(7):
            indices, controls = self.pulse.segment_channels(segment)
            omega = self.pulse.omega[indices]
            k = self.pulse.k
            base = self.pulse.base[indices] + self.pulse.scales[indices]*coefficients[indices, 0]
            sine = self.pulse.scales[indices, None]*coefficients[indices, 1:1+k]
            cosine = self.pulse.scales[indices, None]*coefficients[indices, 1+k:]
            generators = self.segment_time*PTM_CONTROLS[controls]

            def rhs(tau, flat):
                amplitudes = base + np.sum(sine*np.sin(omega*tau) + cosine*np.cos(omega*tau), axis=1)
                generator = drift + np.einsum("c,cab->ab", amplitudes, generators)
                return (generator @ flat.reshape(count, 16, 16)).ravel()

            max_step = min(1.0, 2*np.pi/(self.points_per_period*np.max(omega)))
            solved = solve_ivp(rhs, (0.0, 1.0), state.ravel(), method="DOP853",
                               rtol=self.rtol, atol=self.atol, max_step=max_step,
                               t_eval=[1.0])
            self.rhs_calls += solved.nfev
            if not solved.success or solved.y.shape[1] != 1:
                raise RuntimeError(f"continuous propagation failed: {solved.message}")
            state = solved.y[:, -1].reshape(count, 16, 16)
        self.propagations += count
        if not np.all(np.isfinite(state)) or np.max(np.abs(state[:, 0]-np.eye(16)[0])) > 1e-7:
            raise FloatingPointError("nonfinite or non-trace-preserving continuous channel")
        return state

    def objective(self, coefficients, detunings, weights):
        channels = self.channels(coefficients, detunings)
        values = (np.einsum("ab,nab->n", self.target, channels) + 4)/20
        if np.any(values < 0.2-1e-7) or np.any(values > 1+1e-7):
            raise FloatingPointError("invalid average gate fidelity")
        mean = float(weights @ values)
        std = float(np.sqrt(weights @ (values-mean)**2))
        return mean, std


def optimize(pulse, dynamics, settings, test_detuning=None, callback=None, call_callback=None):
    nodes, weights = gaussian_ensemble(settings["detuning_std"], settings["robust_quadrature_order"])
    iterations = int(settings["iterations"])
    rows = []
    best = {"mean": -np.inf, "std": 0.0, "theta": None, "coefficients": None}
    calls = 0
    objective_seconds = objective_cpu = diagnostic_seconds = diagnostic_cpu = 0.0
    test_solves = 0
    start = time.perf_counter()
    cpu_start = time.process_time()
    prior_evaluated = None
    heldout = None
    initial_theta = np.zeros(pulse.dimension)

    def objective(theta):
        nonlocal calls, objective_seconds, objective_cpu
        t, c = time.perf_counter(), time.process_time()
        coefficients = pulse.project(theta)
        mean, std = dynamics.objective(coefficients, nodes, weights)
        objective_seconds += time.perf_counter()-t
        objective_cpu += time.process_time()-c
        calls += 1
        improved = mean > best["mean"]
        if improved:
            best.update(mean=mean, std=std, theta=np.array(theta).copy(), coefficients=coefficients.copy())
        if call_callback:
            call_callback({"objective_evaluations": calls, "candidate_objective_average_gate_fidelity": mean,
                           "incumbent_objective_average_gate_fidelity": best["mean"],
                           "improved": int(improved), "objective_cpu_seconds": objective_cpu})
        return 1-mean

    def record(iteration):
        nonlocal prior_evaluated, heldout, diagnostic_seconds, diagnostic_cpu, test_solves
        if test_detuning is not None and (prior_evaluated is None
                or not np.array_equal(prior_evaluated, best["coefficients"])):
            t, c = time.perf_counter(), time.process_time()
            heldout, _ = dynamics.objective(best["coefficients"], np.asarray(test_detuning)[None], np.ones(1))
            test_solves += 1
            diagnostic_seconds += time.perf_counter()-t
            diagnostic_cpu += time.process_time()-c
            prior_evaluated = best["coefficients"].copy()
        row = dict(iteration=iteration, average_gate_fidelity=heldout,
                   process_trace_fidelity=None if heldout is None else (5*heldout-1)/4,
                   infidelity=None if heldout is None else 1-heldout,
                   objective_average_gate_fidelity=best["mean"], objective_noise_std=best["std"],
                   objective_evaluations=calls, gradient_evaluations=0,
                   optimization_noise_propagations=calls*len(weights),
                   evaluation_noise_propagations=test_solves, rhs_calls=dynamics.rhs_calls,
                   objective_seconds=objective_seconds, objective_cpu_seconds=objective_cpu,
                   diagnostic_seconds=diagnostic_seconds, diagnostic_cpu_seconds=diagnostic_cpu,
                   optimizer_seconds=time.perf_counter()-start-diagnostic_seconds,
                   optimizer_cpu_seconds=time.process_time()-cpu_start-diagnostic_cpu,
                   wall_seconds=time.perf_counter()-start)
        rows.append(row)
        if callback:
            callback(row)

    initial_value = objective(initial_theta)
    record(0)
    initialization_seconds = initialization_cpu = None
    initialization_calls = None

    def scipy_objective(theta):
        nonlocal initialization_seconds, initialization_cpu, initialization_calls
        # The KAK vertex has already been scored for row zero.
        if scipy_objective.calls == 0:
            value = initial_value
        else:
            value = objective(theta)
        scipy_objective.calls += 1
        if scipy_objective.calls == pulse.dimension+1:
            initialization_seconds = time.perf_counter()-start-diagnostic_seconds
            initialization_cpu = time.process_time()-cpu_start-diagnostic_cpu
            initialization_calls = calls
        return value

    scipy_objective.calls = 0

    def updated(_):
        record(len(rows))

    result = minimize(scipy_objective, initial_theta, method="Nelder-Mead", callback=updated,
                      options={"initial_simplex": pulse.initial_simplex(settings.get("simplex_step", 0.05)),
                               "adaptive": True, "maxiter": iterations+1,
                               "xatol": -1.0, "fatol": -1.0})
    # SciPy 1.12 counts the initial simplex as nit=1. Negative tolerances
    # deliberately disable early convergence in this fixed-update experiment.
    if len(rows) != iterations+1 or result.nit != iterations+1 or result.status != 2:
        raise RuntimeError(f"did not complete {iterations} updates: {result.message}, rows={len(rows)}")
    diagnostics = {"scipy_status": int(result.status), "scipy_message": str(result.message),
                   "scipy_nit_including_initial_simplex": int(result.nit),
                   "completed_updates": iterations, "initialization_seconds": initialization_seconds,
                   "initialization_cpu_seconds": initialization_cpu,
                   "initialization_objective_evaluations": initialization_calls,
                   "scipy_function_calls": int(result.nfev)}
    return best["theta"], best["coefficients"], rows, diagnostics


def read_contexts(path, count):
    with np.load(path, allow_pickle=False) as cached:
        if len(cached["seeds"]) < count:
            raise ValueError("not enough paired contexts")
        return [dict(seed=int(cached["seeds"][i]), target=cached["targets"][i],
                     noise=cached["noise"][i], analytic_coefficients=cached["analytic_coefficients"][i],
                     analytic_agf=float(cached["analytic_agfs"][i]),
                     rl_agf=float(cached["rl_agfs"][i]) if "rl_agfs" in cached else None)
                for i in range(count)]


def run_sample(task):
    index, context, config, fingerprint = task
    settings = config["crab"]
    directory = Path(config["output_dir"]) / "samples" / f"seed{context['seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    final_path = directory / "eval_result.json"
    if final_path.exists():
        previous = json.loads(final_path.read_text())
        if previous["config_fingerprint"] != fingerprint:
            raise ValueError("cannot resume with a different config")
        return previous
    pulse = FourierPulse(context["analytic_coefficients"], config["env_config"],
                         settings["basis_size"], settings["basis_seed"], context["seed"])
    dynamics = ContinuousDynamics(config["env_config"], context["target"], pulse, settings)
    with (directory / "iteration_fidelity.csv").open("w", newline="") as trace, \
            (directory / "objective_calls.csv").open("w", newline="") as calls_file:
        writers = {}

        def emit(handle, name, row):
            if name == "iteration" and row["iteration"] == 0:
                if abs(row["average_gate_fidelity"]-context["analytic_agf"]) > 1e-7:
                    raise AssertionError("continuous KAK replay disagrees with cached RL baseline")
            if name not in writers:
                writers[name] = csv.DictWriter(handle, fieldnames=list(row))
                writers[name].writeheader()
            writers[name].writerow(row)
            if name == "iteration":
                handle.flush()

        theta, coefficients, rows, diagnostics = optimize(
            pulse, dynamics, settings, context["noise"][:2],
            callback=lambda row: emit(trace, "iteration", row),
            call_callback=lambda row: emit(calls_file, "calls", row))
    if abs(rows[0]["average_gate_fidelity"]-context["analytic_agf"]) > 1e-7:
        raise AssertionError("continuous KAK replay disagrees with cached RL baseline")
    strict = dict(settings, rtol=1e-11, atol=1e-13,
                  points_per_period=2*settings.get("points_per_period", 8))
    verifier = ContinuousDynamics(config["env_config"], context["target"], pulse, strict)
    replay_start, replay_cpu_start = time.perf_counter(), time.process_time()
    ptm = verifier.channels(coefficients, context["noise"][None, :2])[0]
    superoperator = PTM_BASIS @ ptm @ PTM_BASIS.conj().T
    replay = qops.average_gate_fidelity_from_process_trace(
        qops.process_trace_fidelity(qops.unitary_to_superoperator(context["target"]), superoperator), 4)
    error = abs(replay-rows[-1]["average_gate_fidelity"])
    if error > 2e-7:
        raise AssertionError(f"continuous integration did not converge: {error}")
    tau = np.linspace(0, 1, 401)
    np.savez_compressed(directory / "final_pulse.npz", raw_optimizer_coefficients=theta.reshape(pulse.shape),
                        fourier_coefficients=coefficients, angular_frequencies_per_segment=pulse.omega,
                        angular_frequencies_per_second=pulse.omega/config["env_config"]["segment_time"],
                        segment_durations_seconds=np.full(7, config["env_config"]["segment_time"]),
                        waveform_kind="continuous_fourier",
                        segment_sample_tau=tau,
                        sampled_controls=np.array([pulse.physical(coefficients, s, tau) for s in range(7)]),
                        samples_are_visualization_only=True, control_names=np.array(CONTROL_NAMES),
                        segment_labels=np.array(SEGMENTS), physical_scales=pulse.scales,
                        target=context["target"], noise=context["noise"],
                        analytic_coefficients=context["analytic_coefficients"], final_superoperator=superoperator)
    result = dict(episode=index, seed=context["seed"], method="robust_crab",
                  basis_size=pulse.k, basis_seed=settings["basis_seed"], dimension=pulse.dimension,
                  iterations=settings["iterations"], detuning_1=float(context["noise"][0]),
                  detuning_2=float(context["noise"][1]), analytic_average_gate_fidelity=context["analytic_agf"],
                  rl_cycle5_average_gate_fidelity=context["rl_agf"],
                  average_gate_fidelity=rows[-1]["average_gate_fidelity"],
                  process_trace_fidelity=rows[-1]["process_trace_fidelity"], infidelity=rows[-1]["infidelity"],
                  final_replay_average_gate_fidelity=float(replay), final_replay_absolute_difference=error,
                  final_replay_seconds=time.perf_counter()-replay_start,
                  final_replay_cpu_seconds=time.process_time()-replay_cpu_start,
                  objective_average_gate_fidelity=rows[-1]["objective_average_gate_fidelity"],
                  objective_noise_std=rows[-1]["objective_noise_std"], status="completed_fixed_updates",
                  config_fingerprint=fingerprint, **diagnostics)
    for field in ("objective_evaluations", "optimization_noise_propagations", "evaluation_noise_propagations",
                  "gradient_evaluations", "optimizer_seconds", "optimizer_cpu_seconds", "diagnostic_seconds",
                  "diagnostic_cpu_seconds", "wall_seconds", "rhs_calls"):
        result[field] = rows[-1][field]
    result["evaluation_noise_propagations"] += 1
    save_json(final_path, result)
    return result


def aggregate(config, results, failures):
    root = Path(config["output_dir"])
    settings = config["crab"]
    count, requested = len(results), settings["eval_episodes"]
    summary = dict(method="robust_crab", basis_size=settings["basis_size"], basis_seed=settings["basis_seed"],
                   optimizer="scipy_adaptive_nelder_mead", waveform="continuous_fourier",
                   requested_episodes=requested, eval_episodes=count, failed_episodes=len(failures),
                   complete=count+len(failures)==requested, all_successful=count==requested,
                   iteration_count=settings["iterations"], total_time_seconds=7*config["env_config"]["segment_time"],
                   std_definition="population std across independent target/noise contexts (ddof=0)",
                   evaluation_scope="one held-out detuning pair per target; never used in optimization",
                   failures=failures)
    if results:
        results = sorted(results, key=lambda row: row["episode"])
        write_csv(root / "eval_results.csv", results)
        fields = ("average_gate_fidelity", "infidelity", "objective_average_gate_fidelity", "objective_noise_std")
        sums = np.zeros((settings["iterations"]+1, len(fields)))
        squares = np.zeros_like(sums)
        for result in results:
            with (root / "samples" / f"seed{result['seed']}" / "iteration_fidelity.csv").open() as handle:
                trace = list(csv.DictReader(handle))
            if [int(row["iteration"]) for row in trace] != list(range(settings["iterations"]+1)):
                raise ValueError("incomplete iteration trace")
            data = np.array([[float(row[field]) for field in fields] for row in trace])
            sums += data
            squares += data**2
        means = sums/count
        stds = np.sqrt(np.maximum(0.0, squares/count-means**2))
        stats = []
        for iteration in range(len(means)):
            row = {"iteration": iteration, "n_samples": count}
            for j, field in enumerate(fields):
                row[field+"_mean"] = float(means[iteration, j])
                row[field+"_std"] = float(stds[iteration, j])
                row[field+"_sem"] = float(stds[iteration, j]/np.sqrt(count-1)) if count > 1 else None
            stats.append(row)
        write_csv(root / "iteration_summary.csv", stats)
        for field in fields + ("process_trace_fidelity", "analytic_average_gate_fidelity",
                               "rl_cycle5_average_gate_fidelity", "optimizer_seconds", "optimizer_cpu_seconds"):
            if all(result[field] is not None for result in results):
                values = np.array([result[field] for result in results])
                summary[field] = float(values.mean())
                summary[field+"_std"] = float(values.std())
        if all(r["rl_cycle5_average_gate_fidelity"] is not None for r in results):
            differences = np.array([r["average_gate_fidelity"]-r["rl_cycle5_average_gate_fidelity"] for r in results])
            summary.update(paired_crab_minus_rl_mean=float(differences.mean()),
                           paired_crab_minus_rl_std=float(differences.std()),
                           paired_win_rate_vs_rl=float(np.mean(differences > 1e-10)))
    save_json(root / "eval_summary.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    settings = config["crab"]
    if settings["method"] != "robust":
        raise ValueError("this benchmark implements hidden-detuning robust CRAB only")
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    contexts = read_contexts(config["context_file"], settings["eval_episodes"])
    nodes, weights = gaussian_ensemble(settings["detuning_std"], settings["robust_quadrature_order"])
    save_json(root / "robust_ensemble.json", dict(detunings=nodes.tolist(), weights=weights.tolist(),
                                                test_detuning_used_in_optimization=False))
    workers = min(config["workers"], int(os.environ.get("SLURM_CPUS_PER_TASK", config["workers"])))
    print(json.dumps(dict(basis_size=settings["basis_size"], samples=len(contexts),
                          iterations=settings["iterations"], workers=workers)), flush=True)
    results, failures = [], []
    aggregate(config, results, failures)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_sample, (i, context, config, fingerprint)): i
                   for i, context in enumerate(contexts)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"completed {len(results)}/{len(contexts)} seed={result['seed']} "
                      f"F_avg={result['average_gate_fidelity']:.10f}", flush=True)
            except Exception as exc:
                failures.append(dict(episode=index, error=repr(exc), traceback=traceback.format_exc()))
                print(f"FAILED episode={index}: {exc!r}", flush=True)
            completed = len(results)+len(failures)
            if completed == 1 or completed % max(workers, 64) == 0:
                aggregate(config, results, failures)
    aggregate(config, results, failures)
    if failures:
        raise SystemExit(f"{len(failures)} samples failed; see eval_summary.json")


if __name__ == "__main__":
    main()

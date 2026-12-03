#!/usr/bin/env python
"""Measure CRAB and GRAPE on the same CPU, excluding held-out diagnostics."""

import argparse
from datetime import datetime, timezone
import json
import math
import platform
from pathlib import Path
import time

import numpy as np
import scipy
import yaml

from crab import (ContinuousDynamics, FourierPulse, Dynamics, PulseMap,
                  gaussian_ensemble, optimize, read_contexts, save_json)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--validation-contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--pilot-iterations", type=int, default=24)
    args = parser.parse_args()
    config = yaml.safe_load((args.reference/"configs/robust_bins140.yaml").read_text())
    env = config["env_config"]
    contexts = read_contexts(args.validation_contexts, args.samples)
    settings = dict(method="robust", detuning_std=env["noise"]["detuning_std"],
                    robust_quadrature_order=7, basis_seed=17, iterations=args.pilot_iterations,
                    rtol=1e-8, atol=1e-10, points_per_period=8, simplex_step=0.05)
    nodes, weights = gaussian_ensemble(settings["detuning_std"], 7)
    report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), host=platform.node(),
                  scipy=scipy.__version__, validation_seeds=[c["seed"] for c in contexts],
                  reference=str(args.reference.resolve()), settings=settings,
                  timing_scope="single-thread process CPU time; no held-out evaluation or logging callbacks",
                  formula="max(300, ceil((estimated_GRAPE_CPU - CRAB_simplex_CPU) / CRAB_update_CPU))",
                  grape=[], crab=[], recommended_iterations={})
    # Counts are from the complete 1,600-case reference, not historical wall time.
    import csv
    with (args.reference/"robust_bins140/eval_results.csv").open() as handle:
        grape_results = list(csv.DictReader(handle))
    mean_calls = float(np.mean([int(row["objective_evaluations"]) for row in grape_results]))
    for context in contexts:
        mapping = PulseMap(context["analytic_coefficients"], env, 140)
        dynamics = Dynamics(env, context["target"], 140)
        z = np.random.default_rng(context["seed"]).uniform(-0.2, 0.2, mapping.shape)
        times = {False: [], True: []}
        for repeat in range(3):
            for gradient in (False, True):
                start = time.process_time()
                _, _, derivative = dynamics.objective(mapping.physical(z), nodes, weights, gradient=gradient)
                if gradient:
                    mapping.pullback(z, derivative)
                elapsed = time.process_time()-start
                if repeat:
                    times[gradient].append(elapsed)
        forward, gradient = np.median(times[False]), np.median(times[True])
        estimated = (mean_calls-300)*forward + 300*gradient
        report["grape"].append(dict(seed=context["seed"], forward_objective_cpu=float(forward),
                                     gradient_objective_cpu=float(gradient),
                                     estimated_300_update_cpu=float(estimated), mean_objective_calls=mean_calls))
        save_json(args.output, report)
        print(json.dumps(report["grape"][-1]), flush=True)
        for k in (2, 4):
            pulse = FourierPulse(context["analytic_coefficients"], env, k, 17, context["seed"])
            dynamics = ContinuousDynamics(env, context["target"], pulse, settings)
            _, _, rows, details = optimize(pulse, dynamics, settings)
            initial = details["initialization_cpu_seconds"]
            per_update = (rows[-1]["optimizer_cpu_seconds"]-initial)/args.pilot_iterations
            equal_iterations = max(0, math.ceil((estimated-initial)/per_update))
            entry = dict(seed=context["seed"], basis_size=k, initialization_cpu=initial,
                         mean_update_cpu=per_update, mean_update_function_calls=(rows[-1]["objective_evaluations"]
                         -details["initialization_objective_evaluations"])/args.pilot_iterations,
                         estimated_equal_cost_iterations=equal_iterations,
                         estimated_300_update_cpu=initial+300*per_update)
            report["crab"].append(entry)
            save_json(args.output, report)
            print(json.dumps(entry), flush=True)
    for k in (2, 4):
        entries = [row for row in report["crab"] if row["basis_size"] == k]
        iterations = max(300, math.ceil(np.median([row["estimated_equal_cost_iterations"] for row in entries])))
        report["recommended_iterations"][str(k)] = iterations
    report["complete"] = True
    save_json(args.output, report)
    print(json.dumps(report["recommended_iterations"]), flush=True)


if __name__ == "__main__":
    main()

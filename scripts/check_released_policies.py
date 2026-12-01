#!/usr/bin/env python
"""Replay released policies on test tasks and compare with the stored results.

Example (32 evenly spaced tasks of one run, four processes):

    python scripts/prepare_contexts.py --config configs/su4_segment.yaml \\
        --output-dir work/contexts/su4_test --split test \\
        --reference-file results/contexts/su4_test_references.npz
    python scripts/check_released_policies.py \\
        --run results/runs/su4_segment/seed17 \\
        --contexts work/contexts/su4_test --tasks 32 --workers 4

For each selected task the script runs the eight released stage policies for
the inference cycles stored in the expected CSV and compares the fidelity after
every stored cycle, and the KAK reference fidelity when the CSV has it. The
exit status is nonzero when any difference exceeds ``--tolerance``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from walsh_rl.envs.calibration_env import STAGE_ORDER, CalibrationEnv
from walsh_rl.training.inference_cycles import _run_sample, load_policy_bundle
from walsh_rl.training.staged_training import ContextDataset, _environment_signature

_STATE: dict | None = None


def _initialize(contexts: str, run: str, cycles: int, cached_noise: bool) -> None:
    global _STATE
    config, policies = load_policy_bundle([str(Path(run) / "stages" / key) for key in STAGE_ORDER])
    _STATE = {
        "base": ContextDataset(contexts, "test"),
        "policies": policies,
        "envs": {key: CalibrationEnv(config, active_stage=key, use_cached_noise=cached_noise) for key in STAGE_ORDER},
        "cycles": cycles,
    }


def _replay(index: int) -> tuple[int, float, list[float]]:
    result = _run_sample(_STATE["base"].row(index), _STATE["policies"], _STATE["envs"], _STATE["cycles"])
    return int(result["seed"]), float(result["analytic_agf"]), result["retained_cycle_agfs"].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="results/runs/<setting>/seed<N>")
    parser.add_argument("--contexts", required=True, help="context cache with a test split")
    parser.add_argument("--expected", help="CSV of stored fidelities (default: <run>/evaluation/test_fidelity_by_cycle.csv)")
    parser.add_argument("--tasks", type=int, default=32, help="number of evenly spaced tasks; 0 means all")
    parser.add_argument("--use-cached-noise", action="store_true", help="needed for the detuning contexts")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report", help="write the comparison as JSON")
    args = parser.parse_args()

    run = Path(args.run).resolve()
    missing = [key for key in STAGE_ORDER if not (run / "stages" / key / "policy.pt").exists()]
    if missing:
        raise SystemExit(
            f"{run} has no policy files ({', '.join(missing)}). Only the training-seed-17 runs ship their "
            "policies; the others are listed with their SHA-256 under policies_not_in_repository in "
            "results/manifest.json (see docs/results.md).")
    expected_path = Path(args.expected) if args.expected else run / "evaluation/test_fidelity_by_cycle.csv"
    with expected_path.open(newline="", encoding="utf-8") as handle:
        expected = {int(row["context_seed"]): row for row in csv.DictReader(handle)}
    columns = next(iter(expected.values())).keys()
    cycle_columns = sorted((int(name.split("_")[1]), name) for name in columns if name.startswith("cycle_"))
    cycles = cycle_columns[-1][0]

    base = ContextDataset(args.contexts, "test")
    config, _ = load_policy_bundle([str(run / "stages" / key) for key in STAGE_ORDER])
    if _environment_signature(base.env_config) != _environment_signature(config):
        raise SystemExit("context cache and policies use different environment settings")
    count = base.size if args.tasks <= 0 else min(args.tasks, base.size)
    indices = np.unique(np.linspace(0, base.size - 1, count).round().astype(int)).tolist()

    initargs = (str(Path(args.contexts).resolve()), str(run), cycles, args.use_cached_noise)
    if args.workers == 1:
        _initialize(*initargs)
        results = [_replay(index) for index in indices]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=_initialize, initargs=initargs) as pool:
            results = list(pool.map(_replay, indices, chunksize=1))

    rows = []
    for seed, kak, replayed in results:
        stored = expected[seed]
        row = {"context_seed": seed}
        if "kak_reference" in stored:
            row["kak_reference_error"] = abs(kak - float(stored["kak_reference"]))
        row["cycle_errors"] = {name: abs(replayed[number - 1] - float(stored[name])) for number, name in cycle_columns}
        row["max_error"] = max([row.get("kak_reference_error", 0.0), *row["cycle_errors"].values()])
        rows.append(row)
    worst = max(rows, key=lambda row: row["max_error"])
    report = {
        "run": str(run),
        "expected": str(expected_path.resolve()),
        "tasks_checked": len(rows),
        "tolerance": args.tolerance,
        "tasks_within_tolerance": sum(row["max_error"] <= args.tolerance for row in rows),
        "max_error": worst["max_error"],
        "worst_task": worst["context_seed"],
        "tasks": rows,
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{run.parent.name}/{run.name}: {report['tasks_within_tolerance']}/{len(rows)} tasks within "
          f"{args.tolerance:g}; max error {report['max_error']:.3g} (task {report['worst_task']})", flush=True)
    if report["tasks_within_tolerance"] != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

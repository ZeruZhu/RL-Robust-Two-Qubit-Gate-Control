#!/usr/bin/env python
"""Rebuild the KAK reference pulses of the paper's random-SU(4) test split.

The KAK decomposition fixes each single-qubit factor only up to its sign, and
which sign ``canonical_decomposition`` returns depends on floating-point
details of the eigensolver. On some numerical environments, about one task in
six of the paper's test split therefore gets a different reference pulse than
the one used in the paper, with a different KAK fidelity.

The paper's per-task KAK fidelities are stored in results/. For each test task
this tool keeps the reference computed here when it reproduces the stored
fidelity, and otherwise searches the 15 other sign patterns of the four SU(2)
factors. It stops with an error unless exactly one pattern reproduces the
stored fidelity. The output pins the test references for
``scripts/prepare_contexts.py --reference-file``. Policy replay on these
references is checked by ``scripts/check_released_policies.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from walsh_rl.baselines.two_qubit_kak import kak_exchange_coefficients
from walsh_rl.config import load_config
from walsh_rl.envs.two_qubit_env import TwoQubitWalshEnv

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = tuple(itertools.product((1, -1), repeat=4))


def stored_kak_fidelities(path: Path) -> dict[int, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {int(row["context_seed"]): float(row["kak_reference"]) for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(ROOT / "configs/su4_segment.yaml"))
    parser.add_argument(
        "--stored",
        default=str(ROOT / "results/runs/su4_segment/seed17/evaluation/test_fidelity_by_cycle.csv"),
        help="CSV with context_seed and the paper's kak_reference fidelity",
    )
    parser.add_argument("--output", default=str(ROOT / "results/contexts/su4_test_references.npz"))
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()

    config = load_config(args.config)
    stored = stored_kak_fidelities(Path(args.stored))
    seeds = np.asarray(sorted(stored), dtype=np.int64)
    env = TwoQubitWalshEnv(config)
    coefficients, signs, fidelities = [], [], []
    for seed in seeds:
        env.reset(seed=int(seed))
        target = env.target.copy()
        hits = []
        for pattern in PATTERNS:
            candidate = kak_exchange_coefficients(config, target, env.initial, factor_signs=pattern)
            fidelity = env.evaluate_physical_coefficients(candidate)["average_gate_fidelity"]
            if abs(fidelity - stored[int(seed)]) <= args.tolerance:
                hits.append((pattern, candidate, fidelity))
            if pattern == PATTERNS[0] and hits:
                break  # the default decomposition already reproduces the paper
        if len(hits) != 1:
            raise RuntimeError(f"task {seed}: {len(hits)} sign patterns reproduce the stored KAK fidelity")
        pattern, candidate, fidelity = hits[0]
        coefficients.append(candidate)
        signs.append(pattern)
        fidelities.append(fidelity)
    env.close()

    signs = np.asarray(signs, dtype=np.int8)
    fidelities = np.asarray(fidelities)
    expected = np.asarray([stored[int(seed)] for seed in seeds])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        seeds=seeds,
        analytic_coefficients=np.stack(coefficients),
        analytic_agfs=expected,
        factor_signs=signs,
    )
    changed = int(np.any(signs != 1, axis=1).sum())
    summary = {
        "description": (
            "KAK reference pulses of the random-SU(4) test split, rebuilt so that every task "
            "reproduces the paper's stored KAK fidelity. factor_signs records the sign applied "
            "to (right_1, right_2, left_1, left_2) relative to the decomposition computed in "
            "the environment that ran this tool; the coefficients themselves are absolute."
        ),
        "stored_fidelities": str(Path(args.stored).resolve().relative_to(ROOT)),
        "config": str(Path(args.config).resolve().relative_to(ROOT)),
        "tasks": int(seeds.size),
        "tasks_with_changed_signs": changed,
        "max_abs_kak_fidelity_error": float(np.max(np.abs(fidelities - expected))),
        "tolerance": args.tolerance,
        "numpy": np.__version__,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    register_in_manifest(output, Path(args.stored))
    print(json.dumps(summary, indent=2))


def register_in_manifest(output: Path, stored: Path) -> None:
    """Record the two output files in results/manifest.json when they live under results/."""
    results = ROOT / "results"
    manifest_path = results / "manifest.json"
    if not manifest_path.exists() or not output.resolve().is_relative_to(results):
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
    source = [{"path": str(stored.resolve().relative_to(results)), "sha256": digest(stored)}]
    entries = [
        {"path": str(path.resolve().relative_to(results)), "sha256": digest(path), "derived_from": source,
         "how": "rebuilt by tools/reconstruct_test_references.py to reproduce every stored KAK fidelity"}
        for path in (output, output.with_suffix(".json"))
    ]
    names = {entry["path"] for entry in entries}
    manifest["files"] = sorted([item for item in manifest["files"] if item["path"] not in names] + entries,
                               key=lambda item: item["path"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Take the paper's KAK reference pulses from an original test-context file.

The research runs stored their test tasks in ``contexts/base/test.npz`` on the
cluster; these files were never committed to the research repository. This
tool copies the reference pulses out of such a file into a small file for
``scripts/prepare_contexts.py --reference-file`` and checks, without any
simulation, that the file belongs to the stored results:

* its task seeds are the stored test seeds,
* its KAK fidelity of every task equals the stored ``kak_reference``,
* with ``--shared`` (fixed target such as CNOT): all tasks have the same
  target and the same reference pulse, which is also written as
  ``common_coefficients`` so that it pins training and validation tasks too.

``prepare_contexts.py --reference-file`` then recomputes the KAK fidelity of
every listed task on the user's machine and stops if one differs.

Example:

    python tools/extract_test_references.py --shared \\
        --original <research run>/contexts/base/test.npz \\
        --stored results/runs/cnot_segment/seed17/evaluation/test_fidelity_by_cycle.csv \\
        --output results/contexts/cnot_test_references.npz \\
        --research-path RL_results/coworker_localtrunc_cnot_d5e6_nullguard_20260917/contexts/base/test.npz
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stored_kak_fidelities(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (np.asarray([int(row["context_seed"]) for row in rows], dtype=np.int64),
            np.asarray([float(row["kak_reference"]) for row in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", required=True, help="original contexts/base/test.npz of a research run")
    parser.add_argument("--stored", required=True, help="CSV with context_seed and kak_reference")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shared", action="store_true", help="all tasks share one target and reference pulse")
    parser.add_argument("--research-path", help="path of the original file in the research run directory, for the record")
    args = parser.parse_args()

    original = Path(args.original)
    with np.load(original, allow_pickle=False) as payload:
        seeds = payload["seeds"].astype(np.int64)
        targets = payload["targets"]
        coefficients = payload["analytic_coefficients"]
        agfs = payload["analytic_agfs"]
    stored_seeds, stored_agfs = stored_kak_fidelities(Path(args.stored))
    if not np.array_equal(seeds, stored_seeds):
        raise SystemExit("the original file holds other task seeds than the stored results")
    kak_error = float(np.max(np.abs(agfs - stored_agfs)))
    if kak_error > 1e-12:
        raise SystemExit(f"KAK fidelities differ from the stored ones by up to {kak_error:.3e}")

    arrays = {"seeds": seeds, "analytic_coefficients": coefficients, "analytic_agfs": agfs}
    if args.shared:
        if not np.array_equal(targets, np.broadcast_to(targets[0], targets.shape)):
            raise SystemExit("--shared: the tasks have different targets")
        if not np.array_equal(coefficients, np.broadcast_to(coefficients[0], coefficients.shape)):
            raise SystemExit("--shared: the tasks have different reference pulses")
        arrays["common_coefficients"] = coefficients[0]
        arrays["common_target"] = targets[0]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    original_sha256 = sha256(original)
    summary = {
        "description": (
            "KAK reference pulses of the paper's test tasks, copied unchanged from the original test "
            "contexts of the research run"
            + ("; common_coefficients is the one pulse shared by all tasks of this fixed target"
               if args.shared else "")
            + "."
        ),
        "original_file": args.research_path or original.name,
        "original_sha256": original_sha256,
        "stored_fidelities": str(Path(args.stored).resolve().relative_to(ROOT)),
        "tasks": int(seeds.size),
        "shared_pulse": bool(args.shared),
        "max_abs_kak_fidelity_difference_to_stored": kak_error,
        "sha256": sha256(output),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    register_in_manifest(output, args.research_path, original_sha256)
    print(json.dumps(summary, indent=2))


def register_in_manifest(output: Path, research_path: str | None, original_sha256: str) -> None:
    """Record the two output files in results/manifest.json when they live under results/."""
    results = ROOT / "results"
    manifest_path = results / "manifest.json"
    if not manifest_path.exists() or not output.resolve().is_relative_to(results):
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = [{"path": research_path or "unknown", "sha256": original_sha256}]
    entries = [
        {"path": str(path.resolve().relative_to(results)), "sha256": sha256(path), "derived_from": source,
         "how": ("reference pulses copied by tools/extract_test_references.py from the original test "
                 "contexts (cluster only, not in the research repository)")}
        for path in (output, output.with_suffix(".json"))
    ]
    names = {entry["path"] for entry in entries}
    manifest["files"] = sorted([item for item in manifest["files"] if item["path"] not in names] + entries,
                               key=lambda item: item["path"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

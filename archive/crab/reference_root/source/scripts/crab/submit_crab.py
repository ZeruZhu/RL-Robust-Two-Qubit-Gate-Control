#!/usr/bin/env python
"""Snapshot and submit the two paired, continuous-Fourier robust CRAB jobs."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = next(p for p in HERE.parents if (p / "RL_results").is_dir())
GRAPE = PROJECT / "GRAPE"
REFERENCE = GRAPE / "outputs/20260922_033510_followup_exchange210ns_robust_bins140_1600_iter300"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--partition", default="long-40core-shared")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    if not calibration.get("complete"):
        raise ValueError("cost calibration is not complete")
    if Path(calibration["reference"]).resolve() != args.reference.resolve():
        raise ValueError("cost calibration is for a different reference")
    expected_env = yaml.safe_load((args.reference/"configs/robust_bins140.yaml").read_text())["env_config"]
    root = (args.output_root or GRAPE/"outputs/crab"/(
        datetime.now().strftime("%Y%m%d_%H%M%S")+"_continuous_robust_K2_K4_n1600")).resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name in ("configs", "slurm", "source/scripts/crab"):
        (root/name).mkdir(parents=True)
    shutil.copy2(args.reference/"paired_contexts_1600.npz", root/"paired_contexts_1600.npz")
    with np.load(root/"paired_contexts_1600.npz", allow_pickle=False) as contexts:
        if not np.array_equal(contexts["seeds"], np.arange(920000, 921600)):
            raise ValueError("unexpected paired test contexts")
    # Freeze the reference physics, not unrelated edits in the live RL environment.
    shutil.copytree(args.reference/"source/walsh_rl", root/"source/walsh_rl",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(args.reference/"source/scripts/exchange_grape.py", root/"source/scripts/exchange_grape.py")
    for source in HERE.iterdir():
        if source.is_file() and source.suffix in (".py", ".sh", ".md"):
            shutil.copy2(source, root/"source/scripts/crab"/source.name)
    shutil.copy2(HERE/"README.md", root/"README.md")
    shutil.copy2(args.calibration, root/"cost_calibration.json")
    provenance = dict(reference=str(args.reference.resolve()),
                      context_sha256=hashlib.sha256((root/"paired_contexts_1600.npz").read_bytes()).hexdigest(),
                      source_hashes={str(p.relative_to(root/"source")): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((root/"source").rglob("*")) if p.is_file()},
                      git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                      calibration_file=str(args.calibration.resolve()),
                      source_physics="byte copies from the referenced completed GRAPE run")
    (root/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    jobs = []
    manifest = dict(root=str(root), jobs=jobs)
    for k in (2, 4):
        iterations = int(calibration["recommended_iterations"][str(k)])
        if iterations < 300:
            raise ValueError("the requested minimum is 300 actual updates")
        name = f"robust_K{k}"
        output = root/name
        output.mkdir()
        config = dict(output_dir=str(output), context_file=str(root/"paired_contexts_1600.npz"),
                      workers=args.workers, env_config=expected_env,
                      crab=dict(method="robust", basis_size=k, basis_seed=17, iterations=iterations,
                                eval_episodes=1600, detuning_std=float(expected_env["noise"]["detuning_std"]),
                                robust_quadrature_order=7, optimizer="scipy_adaptive_nelder_mead",
                                waveform="continuous_fourier", initialization="cached_ordered_kak",
                                amplitude_constraints="analytic_global_fourier_envelopes_for_reference_pair_bounds",
                                simplex_step=0.05, rtol=1e-8, atol=1e-10, points_per_period=8,
                                iteration_rule="max(300, measured_estimate_of_equal_GRAPE_CPU_cost)",
                                cost_calibration=str(root/"cost_calibration.json")))
        path = root/"configs"/f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        shutil.copy2(path, output/"config.yaml")
        command = ["sbatch", "--parsable", "--partition", args.partition,
                   "--cpus-per-task", str(args.workers), "--mem", "16G", "--time", "2-00:00:00",
                   "--job-name", f"crab-k{k}-i{iterations}-n1600",
                   "--output", str(root/"slurm"/f"{name}-%j.out"),
                   "--error", str(root/"slurm"/f"{name}-%j.err"),
                   str(root/"source/scripts/crab/run_crab_slurm.sh"), str(path),
                   str(root/"source/scripts/crab")]
        job = dict(name=name, config=str(path), command=command, job_id=None)
        jobs.append(job)
        (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        if args.submit:
            job["job_id"] = subprocess.check_output(command, cwd=PROJECT, text=True).strip().split(";")[0]
        (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        print(json.dumps(job), flush=True)
    print("OUTPUT_ROOT="+str(root), flush=True)


if __name__ == "__main__":
    main()

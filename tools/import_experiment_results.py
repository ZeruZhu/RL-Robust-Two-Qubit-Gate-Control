"""Import the paper's trained policies and recorded results from the research repository.

This one-time tool documents how ``results/`` was built. It reads a checkout of
the research branch (``paper-experiments-20261014``), selects exactly the runs
behind the paper figures, checks each one against the configurations in
``configs/``, and writes them into one directory layout per experiment type.
Every copied or derived file is listed in ``results/manifest.json`` with the
research-repository path and SHA-256 it came from.

No value is computed here that the research repository does not already record:
per-task fidelities are copied from its figure snapshot and cross-checked
against the run summaries and checkpoint hashes stored with each run.

The task context arrays were never committed. Run with ``--source`` on the
cluster checkout, which still holds them, the Fig. 7 test contexts are copied
too. Afterwards run ``tools/extract_test_references.py`` for SU(4) and CNOT; it
adds the pinned test reference pulses to ``results/contexts/`` and to the
manifest.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from walsh_rl.config import dump_config, load_config
from walsh_rl.envs.calibration_env import STAGE_ORDER, parse_stage
from walsh_rl.training.staged_training import StageTrainingConfig, _environment_signature

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "5e587d39dc39c8c72a9dda22559cd17892e73dd3"
SNAPSHOT = "paper_figures/data/guide_snapshot"
SETTINGS = ("su4_segment", "su4_global", "su4_fidelity", "cnot_segment")
# Policy files are released for one training run per setting; the other runs'
# policies stay in the research repository and are listed with their hashes.
POLICY_SEED = 17
UNUSED_CONFIG_KEYS = ("horizon_end", "disable_analytic_reference", "experiment_name")
CYCLES = 10
CONTEXT_ARRAYS_NOTE = (
    "task context arrays (*.npz) were never committed to the research repository; the Fig. 7 test contexts "
    "are released here unchanged, the KAK reference pulses of the SU(4) and CNOT test tasks are in "
    "contexts/, and scripts/prepare_contexts.py regenerates all other contexts")
PROPOSALS_PER_CYCLE = sum(16 if key.startswith("alpha") else 4 for key in STAGE_ORDER)
GPU_EVALUATION_NOTE = (
    "The ten-cycle test evaluation of this run was computed on a GPU. Its cycle-one "
    "fidelities differ from the CPU-materialized training cache by up to {error:.2e} "
    "for a few tasks; the research repository audited these tasks on CPU "
    "(paper_figures/data/segment_projection_cpu_replay_audit.json) and the paper uses "
    "the complete GPU evaluation recorded here."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


TEXT_SUFFIXES = (".csv", ".json", ".yaml", ".md", ".txt")


class Manifest:
    def __init__(self, source: Path, output: Path):
        self.source, self.output, self.entries, self.external = source, output, [], []

    def record_external(self, source: Path, destination: Path) -> None:
        """List a file that is not copied, with the place in the research repository that holds it."""
        self.external.append(dict(
            path=destination.relative_to(self.output).as_posix(), sha256=sha256(source),
            source=dict(path=source.relative_to(self.source).as_posix(), revision=SOURCE_REVISION),
        ))

    def add(self, destination: Path, sources: list[Path], how: str) -> None:
        self.entries.append(dict(
            path=destination.relative_to(self.output).as_posix(),
            sha256=sha256(destination),
            derived_from=[dict(path=path.relative_to(self.source).as_posix(), sha256=sha256(path))
                          for path in sources],
            how=how,
        ))

    def copy(self, source: Path, destination: Path, how: str = "copied unchanged") -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if destination.suffix in TEXT_SUFFIXES and b"\r\n" in data:
            data = data.replace(b"\r\n", b"\n")
            how = how.replace("unchanged", "with LF line endings")
        destination.write_bytes(data)
        self.add(destination, [source], how)


def strip_unused(config: dict) -> dict:
    config = copy.deepcopy(config)
    for key in UNUSED_CONFIG_KEYS:
        config.pop(key, None)
    return config


def run_config(setting: str, seed: int) -> dict:
    config = load_config(ROOT / "configs" / f"{setting}.yaml")
    config["seed"] = seed
    config["fidelity_only_training"]["seed"] = seed
    return config


def expected_stage_config(config: dict, stage: str) -> dict:
    """Rebuild the stage configuration exactly as scripts/train_stage.py does."""
    training = dict(config["fidelity_only_training"])
    family = parse_stage(stage).family
    training["buffer_size"] = int(training["alpha_buffer_size" if family == "alpha" else "proposal_buffer_size"])
    training["action_noise_sigma"] = float(
        training["alpha_action_noise_sigma" if family == "alpha" else "proposal_action_noise_sigma"])
    for key in ("alpha_buffer_size", "proposal_buffer_size", "alpha_action_noise_sigma",
                "proposal_action_noise_sigma"):
        training.pop(key)
    training["actor_hidden_layers"] = tuple(training["actor_hidden_layers"])
    training["critic_hidden_layers"] = tuple(training["critic_hidden_layers"])
    training.update(env_config=config, active_stage=stage, input_cache_dir="", output_dir="")
    return asdict(StageTrainingConfig(**training))


def comparable_stage_config(config: dict) -> dict:
    config = json.loads(json.dumps(config))
    for key in ("input_cache_dir", "output_dir", "resume_checkpoint", "device"):
        config.pop(key, None)
    config["env_config"] = strip_unused(config["env_config"])
    config["env_config"]["fidelity_only_training"].pop("device", None)
    return config


def import_run(source: Path, output: Path, manifest: Manifest, setting: str, record: dict,
               cycle_rows: list[dict]) -> dict:
    seed = int(record["training_seed"])
    run = source / record["run"]
    evaluation = source / record["evaluation"]
    destination = output / "runs" / setting / f"seed{seed}"
    config = run_config(setting, seed)
    destination.mkdir(parents=True, exist_ok=True)
    dump_config(config, destination / "config.yaml")
    manifest.add(destination / "config.yaml", [run / "stages" / stage / "source_config.yaml" for stage in STAGE_ORDER],
                 f"configs/{setting}.yaml with training seed {seed}; equal to every stage source_config.yaml "
                 "after removing the unused keys " + ", ".join(UNUSED_CONFIG_KEYS))
    signature = _environment_signature(config)
    policy_hashes = []
    for stage in STAGE_ORDER:
        stage_dir = run / "stages" / stage
        stored_env = strip_unused(load_config(stage_dir / "source_config.yaml"))
        assert stored_env == strip_unused(config), (setting, seed, stage, "source_config")
        stored = comparable_stage_config(load_config(stage_dir / "config.yaml"))
        expected = comparable_stage_config(expected_stage_config(config, stage))
        assert stored == expected, (setting, seed, stage, "training config")
        target = destination / "stages" / stage
        policy = stage_dir / "best_policy" / "policy.pt"
        if seed == POLICY_SEED:
            manifest.copy(policy, target / "policy.pt")
        else:
            manifest.record_external(policy, target / "policy.pt")
        manifest.copy(stage_dir / "best_policy" / "metadata.json", target / "policy_metadata.json")
        manifest.copy(stage_dir / "training_eval.csv", target / "validation_curve.csv")
        summary = json.loads((stage_dir / "stage_summary.json").read_text())
        for key in ("input_cache_dir", "materialized_cache_dir"):
            summary.pop(key, None)
        assert summary["training_episodes"] == config["fidelity_only_training"]["stage_episodes"]
        write_json(target / "stage_summary.json", summary)
        manifest.add(target / "stage_summary.json", [stage_dir / "stage_summary.json"],
                     "copied with the cluster path fields input_cache_dir and materialized_cache_dir removed")
        policy_hashes.append(sha256(policy))
        import torch  # only needed to read the stored environment signature
        payload = torch.load(policy, map_location="cpu", weights_only=True)
        assert payload["environment_signature"] == signature, (setting, seed, stage, "signature")
        assert payload["stage_key"] == stage
    requests = sorted(evaluation.glob("evaluation_request.json")) + sorted(evaluation.glob("shards/*.request.json"))
    assert requests, evaluation
    for request in requests:
        recorded = json.loads(request.read_text())
        assert recorded["policy_sha256"] == policy_hashes, (setting, seed, "policy hashes")
        assert recorded["num_cycles"] == CYCLES
    rows = [row for row in cycle_rows if row["method"] == setting and int(row["training_seed"]) == seed]
    assert len(rows) == 2048
    table = [dict(context_seed=int(row["context_seed"]), kak_reference=row["baseline"],
                  **{f"cycle_{cycle}": row[f"fidelity_cycle_{cycle}"] for cycle in range(1, CYCLES + 1)})
             for row in rows]
    assert [row["context_seed"] for row in table] == list(range(920000, 922048))
    fidelity = np.array([[float(row[f"cycle_{cycle}"]) for cycle in range(1, CYCLES + 1)] for row in table])
    kak = np.array([float(row["kak_reference"]) for row in table])
    assert np.all(np.diff(fidelity, axis=1) >= 0) and np.all(fidelity[:, 0] >= kak)
    write_csv(destination / "evaluation" / "test_fidelity_by_cycle.csv", table)
    manifest.add(destination / "evaluation" / "test_fidelity_by_cycle.csv", [source / SNAPSHOT / "cycle_fidelities.csv"],
                 f"rows method={setting}, training_seed={seed} of the figure snapshot; columns renamed")
    checks = []
    if (evaluation / "cycle_summary.json").exists():
        summary = json.loads((evaluation / "cycle_summary.json").read_text())
        recorded = [item["retained_average_gate_fidelity"] for item in summary["cycles"]]
        checks.append(evaluation / "cycle_summary.json")
        consistency = "cycle means equal (1e-12) to the recorded ten-cycle summary"
        np.testing.assert_allclose(fidelity.mean(axis=0), recorded, rtol=0, atol=1e-12)
    elif (evaluation / "validation.json").exists():
        recorded = json.loads((evaluation / "validation.json").read_text())["cycle_means"]
        checks.append(evaluation / "validation.json")
        consistency = "cycle means equal (1e-12) to the recorded ten-cycle validation"
        np.testing.assert_allclose(fidelity.mean(axis=0), recorded, rtol=0, atol=1e-12)
    else:
        # Only the shard requests of this ten-cycle run were committed. Compare the
        # first five cycles with the separate five-cycle evaluation of the same policies.
        earlier = sorted(run.glob("cycles/eval2048*_cycles5/cycle_summary.json"))
        assert len(earlier) == 1, (setting, seed, "no summary")
        summary = json.loads(earlier[0].read_text())
        recorded = [item["retained_average_gate_fidelity"] for item in summary["cycles"]]
        request = json.loads((earlier[0].parent / "evaluation_request.json").read_text())
        assert request["policy_sha256"] == policy_hashes
        checks.extend([earlier[0], earlier[0].parent / "evaluation_request.json"])
        difference = float(np.max(np.abs(fidelity.mean(axis=0)[:5] - recorded[:5])))
        assert difference < 1e-5, (setting, seed, difference)
        consistency = (f"no ten-cycle summary was committed; cycles 1-5 agree with the separate five-cycle "
                       f"evaluation of the same policies to {difference:.1e}")
    note = None
    if record["prior_replay_audit"]:
        note = GPU_EVALUATION_NOTE.format(error=record["cycle_one_replay_error"])
    evaluation_summary = dict(
        setting=setting, training_seed=seed, test_tasks=len(table),
        test_context_seeds=[920000, 922047], inference_cycles=CYCLES,
        pulse_evaluations_per_cycle=PROPOSALS_PER_CYCLE,
        kak_reference_mean_fidelity=float(kak.mean()),
        mean_fidelity_by_cycle=[float(value) for value in fidelity.mean(axis=0)],
        policy_sha256=dict(zip(STAGE_ORDER, policy_hashes)),
        cycle_one_replay_error=record["cycle_one_replay_error"],
        consistency_check=consistency,
        note=note,
        source=dict(revision=SOURCE_REVISION, run=record["run"], evaluation=record["evaluation"]),
    )
    write_json(destination / "evaluation" / "summary.json", evaluation_summary)
    manifest.add(destination / "evaluation" / "summary.json", requests + checks,
                 "means recomputed from test_fidelity_by_cycle.csv; " + consistency +
                 "; policy hashes equal to the evaluation request")
    return dict(seed=seed, policy_sha256=policy_hashes)


def import_detuning(source: Path, output: Path, manifest: Manifest, metadata: dict) -> None:
    detuning = metadata["detuning"]
    evaluation = source / detuning["evaluation_dir"]
    contexts = source / detuning["cache_dir"]
    destination = output / "detuning" / "su4_segment_seed17"
    rows = read_csv(source / SNAPSHOT / "detuning_fidelities.csv")
    assert {row["training_seed"] for row in rows} == {"17"}
    table = [dict(context_seed=int(row["context_seed"]), detuning_bin=int(row["detuning_bin"]),
                  cycle_10=row["fidelity"]) for row in rows]
    assert [row["context_seed"] for row in table] == list(range(940000, 956000))
    assert [row["detuning_bin"] for row in table] == list(np.repeat(np.arange(40), 400))
    write_csv(destination / "test_fidelity_by_bin.csv", table)
    manifest.add(destination / "test_fidelity_by_bin.csv", [source / SNAPSHOT / "detuning_fidelities.csv"],
                 "figure snapshot rows; fidelity after ten inference cycles")
    manifest.copy(contexts / "binning.json", destination / "binning.json")
    if (contexts / "test.npz").exists():  # only in the cluster checkout, never committed
        for name in ("test.npz", "metadata.json", "env_config.yaml"):
            manifest.copy(contexts / name, destination / "contexts" / name,
                          "copied unchanged from the cluster (the research repository never held the context arrays)")
    recorded = json.loads((evaluation / "validation.json").read_text())
    final = np.array([float(row["cycle_10"]) for row in table])
    np.testing.assert_allclose(final.mean(), recorded["cycle_means"][-1], rtol=0, atol=1e-12)
    requests = sorted(evaluation.glob("shards/*.request.json"))
    policies = json.loads((output / "runs/su4_segment/seed17/evaluation/summary.json").read_text())["policy_sha256"]
    for request in requests:
        value = json.loads(request.read_text())
        assert value["policy_sha256"] == list(policies.values())
        assert value["use_cached_noise"] is True and value["num_cycles"] == CYCLES
    write_json(destination / "summary.json", dict(
        setting="su4_segment", training_seed=17, policies="results/runs/su4_segment/seed17",
        test_tasks=len(table), test_context_seeds=[940000, 955999], detuning_bins=40, tasks_per_bin=400,
        bin_width_in_sigma=0.1, inference_cycles=CYCLES, mean_fidelity_after_cycle_10=float(final.mean()),
        kak_reference_mean_fidelity=recorded["kak_mean"], policy_sha256=policies,
        source=dict(revision=SOURCE_REVISION, contexts=detuning["cache_dir"], evaluation=detuning["evaluation_dir"])))
    manifest.add(destination / "summary.json", [evaluation / "validation.json", *requests],
                 "mean equal (1e-12) to the recorded evaluation; policy hashes equal to every shard request")


def import_benchmarks(source: Path, output: Path, manifest: Manifest, kak: dict) -> None:
    snapshot = {(row["target"], int(row["context_seed"])): row
                for row in read_csv(source / SNAPSHOT / "benchmarks.csv")}
    results = source / "GRAPE/paper_results"
    grape_su4 = results / "diagnostics/20261014_convergence_300updates/per_task.csv"
    grape_cnot = results / "grape/20261014_r7-grape-cnot_20261014"
    crab = {target: results / f"crab/20261014_robust_K2_lbfgs300_{target}_20261014" for target in ("su4", "cnot")}

    def grape_rows(target):
        if target == "su4":
            rows = [row for row in read_csv(grape_su4) if row["method_setting"] == "grape_su4"]
            return [dict(context_seed=int(row["seed"]), heldout_fidelity=row["heldout_fidelity"],
                         robust_objective=row["robust_objective"], completed_updates=row["completed_updates"],
                         status=row["optimizer_status"]) for row in rows], [grape_su4]
        optimized = read_csv(grape_cnot / "eval_results.csv")
        assert len({row["objective_average_gate_fidelity"] for row in optimized}) == 1
        replay = read_csv(grape_cnot / "replay_results.csv")
        return [dict(context_seed=int(row["seed"]), heldout_fidelity=row["average_gate_fidelity"],
                     robust_objective=optimized[0]["objective_average_gate_fidelity"],
                     completed_updates=optimized[0]["accepted_updates"], status=optimized[0]["status"])
                for row in replay], [grape_cnot / "eval_results.csv", grape_cnot / "replay_results.csv"]

    def crab_rows(target):
        path = crab[target] / "eval_results.csv"
        return [dict(context_seed=int(row["seed"]), heldout_fidelity=row["average_gate_fidelity"],
                     robust_objective=row["objective_average_gate_fidelity"],
                     completed_updates=row["completed_updates"], status=row["scipy_message"])
                for row in read_csv(path)], [path]

    for target in ("su4", "cnot"):
        for method, builder in (("grape", grape_rows), ("crab", crab_rows)):
            rows, sources = builder(target)
            rows.sort(key=lambda row: row["context_seed"])
            assert [row["context_seed"] for row in rows] == list(range(920000, 922048)), (target, method)
            for row in rows:
                row["kak_reference"] = kak[target][row["context_seed"]]
                recorded = snapshot[(target, row["context_seed"])][method]
                assert float(row["heldout_fidelity"]) == float(recorded), (target, method, row["context_seed"])
                assert float(row["kak_reference"]) == float(snapshot[(target, row["context_seed"])]["kak"])
            ordered = [dict(context_seed=row["context_seed"], kak_reference=row["kak_reference"],
                            heldout_fidelity=row["heldout_fidelity"], robust_objective=row["robust_objective"],
                            completed_updates=row["completed_updates"], status=row["status"]) for row in rows]
            path = output / "benchmarks" / target / f"{method}.csv"
            write_csv(path, ordered)
            manifest.add(path, sources + [source / SNAPSHOT / "benchmarks.csv"],
                         "per-task held-out fidelity, equal to the figure snapshot; KAK reference from the RL test tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="function_basis_rl/walsh_reproduction directory of the research checkout")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    metadata = json.loads((source / SNAPSHOT / "metadata.json").read_text())
    for name, digest in metadata["files"].items():
        assert sha256(source / SNAPSHOT / name) == digest, name
    manifest = Manifest(source, output)
    cycle_rows = read_csv(source / SNAPSHOT / "cycle_fidelities.csv")
    runs = {}
    for setting in SETTINGS:
        records = sorted(metadata["methods"][setting]["runs"], key=lambda item: item["training_seed"])
        runs[setting] = [import_run(source, output, manifest, setting, record, cycle_rows) for record in records]
    kak = {}
    for target, setting in (("su4", "su4_segment"), ("cnot", "cnot_segment")):
        tables = [read_csv(output / "runs" / setting / f"seed{item['seed']}" / "evaluation/test_fidelity_by_cycle.csv")
                  for item in runs[setting]]
        kak[target] = {int(row["context_seed"]): row["kak_reference"] for row in tables[0]}
        for table in tables[1:]:
            assert {int(row["context_seed"]): row["kak_reference"] for row in table} == kak[target]
    for setting in ("su4_global", "su4_fidelity"):
        for item in runs[setting]:
            table = read_csv(output / "runs" / setting / f"seed{item['seed']}" / "evaluation/test_fidelity_by_cycle.csv")
            assert {int(row["context_seed"]): row["kak_reference"] for row in table} == kak["su4"]
    import_detuning(source, output, manifest, metadata)
    import_benchmarks(source, output, manifest, kak)
    excluded = [dict(setting=item["method"], run=item["run"], reason=item["reason"]) for item in metadata["excluded"]]
    write_json(output / "manifest.json", dict(
        source_repository="https://github.com/ZeruZhu/RL_Quantum_Gate_Control",
        source_branch="paper-experiments-20261014", source_revision=SOURCE_REVISION,
        source_directory="function_basis_rl/walsh_reproduction",
        runs={setting: [item["seed"] for item in values] for setting, values in runs.items()},
        excluded_incomplete_runs=excluded,
        not_included=dict(
            training_metrics="per-episode training logs (training_metrics.csv, about 600 MB) stay in the research repository",
            context_arrays=CONTEXT_ARRAYS_NOTE,
            per_task_raw_arrays="raw inference arrays (*.npy) are cluster-only; their per-task fidelities are in evaluation/",
        ),
        files=sorted(manifest.entries, key=lambda item: item["path"]),
        policies_not_in_repository=dict(
            note=(f"Only the policies of training seed {POLICY_SEED} are included. The policies of the other "
                  "runs are best_policy/policy.pt files in the research repository at the source revision; "
                  "place them at the listed path to replay those runs."),
            files=sorted(manifest.external, key=lambda item: item["path"]),
        ),
    ))
    print(f"Imported {sum(len(values) for values in runs.values())} runs into {output}")


if __name__ == "__main__":
    main()

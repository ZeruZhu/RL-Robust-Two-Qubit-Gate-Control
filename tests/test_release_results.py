"""Consistency checks of the released results, configurations and figure numbers."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from walsh_rl.baselines.two_qubit_kak import kak_exchange_coefficients
from walsh_rl.config import load_config
from walsh_rl.envs.calibration_env import STAGE_ORDER
from walsh_rl.envs.two_qubit_env import TwoQubitWalshEnv

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SETTINGS = {
    "su4_segment": (17, 29, 43, 61, 73, 101),
    "su4_global": (17, 29, 43, 61, 73, 101),
    "su4_fidelity": (17, 29, 43, 61, 73, 101),
    "cnot_segment": (17, 29, 43, 61, 89, 101),
}
TEST_SEEDS = np.arange(920000, 922048)
MANIFEST = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cycle_ten(setting: str) -> np.ndarray:
    return np.array([[float(row["cycle_10"]) for row in _rows(RESULTS / "runs" / setting / f"seed{seed}"
                                                                / "evaluation/test_fidelity_by_cycle.csv")]
                     for seed in SETTINGS[setting]])


def test_manifest_lists_every_result_file_with_its_hash():
    manifest = MANIFEST
    listed = {item["path"]: item["sha256"] for item in manifest["files"]}
    present = {str(path.relative_to(RESULTS)) for path in RESULTS.rglob("*")
               if path.is_file() and path.name != "manifest.json"}
    assert present == set(listed)
    for name, digest in listed.items():
        assert _sha256(RESULTS / name) == digest, name
    assert {key: tuple(value) for key, value in manifest["runs"].items()} == SETTINGS


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_runs_use_the_released_configuration_and_policies(setting):
    for seed in SETTINGS[setting]:
        run = RESULTS / "runs" / setting / f"seed{seed}"
        config = load_config(run / "config.yaml")
        released = load_config(ROOT / "configs" / f"{setting}.yaml")
        assert config["seed"] == seed and config["fidelity_only_training"]["seed"] == seed
        for value in (config, released):
            value.pop("seed")
            value["fidelity_only_training"].pop("seed")
        assert config == released
        summary = json.loads((run / "evaluation/summary.json").read_text(encoding="utf-8"))
        assert list(summary["policy_sha256"]) == list(STAGE_ORDER)
        external = {item["path"]: item["sha256"] for item in MANIFEST["policies_not_in_repository"]["files"]}
        for stage in STAGE_ORDER:
            policy = run / "stages" / stage / "policy.pt"
            if seed == 17:
                assert _sha256(policy) == summary["policy_sha256"][stage]
            else:
                assert not policy.exists()
                assert external[str(policy.relative_to(RESULTS))] == summary["policy_sha256"][stage]
        rows = _rows(run / "evaluation/test_fidelity_by_cycle.csv")
        np.testing.assert_array_equal([int(row["context_seed"]) for row in rows], TEST_SEEDS)
        means = np.array([[float(row[f"cycle_{cycle}"]) for cycle in range(1, 11)] for row in rows]).mean(axis=0)
        np.testing.assert_allclose(means, summary["mean_fidelity_by_cycle"], rtol=0, atol=1e-12)


# SHA-256 of the original contexts/base/test.npz of the research runs (cluster only)
ORIGINAL_TEST_CONTEXTS = {
    "su4": "39c4455e",
    "cnot": "a38c11a1",
}


@pytest.mark.parametrize("target", sorted(ORIGINAL_TEST_CONTEXTS))
def test_pinned_references_record_their_original_file(target):
    path = RESULTS / f"contexts/{target}_test_references.npz"
    record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["original_sha256"].startswith(ORIGINAL_TEST_CONTEXTS[target])
    assert record["sha256"] == _sha256(path)
    assert record["max_abs_kak_fidelity_difference_to_stored"] == 0.0
    assert record["tasks"] == TEST_SEEDS.size and record["shared_pulse"] == (target == "cnot")
    derived = {item["path"]: item["derived_from"] for item in MANIFEST["files"]}
    assert derived[str(path.relative_to(RESULTS))][0]["sha256"] == record["original_sha256"]


def test_pinned_su4_references_match_every_su4_run():
    with np.load(RESULTS / "contexts/su4_test_references.npz") as payload:
        seeds, agfs = payload["seeds"], payload["analytic_agfs"]
    np.testing.assert_array_equal(seeds, TEST_SEEDS)
    for setting in ("su4_segment", "su4_global", "su4_fidelity"):
        for seed in SETTINGS[setting]:
            rows = _rows(RESULTS / "runs" / setting / f"seed{seed}" / "evaluation/test_fidelity_by_cycle.csv")
            np.testing.assert_array_equal([float(row["kak_reference"]) for row in rows], agfs)


def test_pinned_reference_reproduces_the_stored_kak_fidelity():
    config = load_config(ROOT / "configs/su4_segment.yaml")
    with np.load(RESULTS / "contexts/su4_test_references.npz") as payload:
        coefficients, agfs = payload["analytic_coefficients"], payload["analytic_agfs"]
    env = TwoQubitWalshEnv(config)
    for index in (0, 5, 14, 1000, 2047):
        env.reset(seed=int(TEST_SEEDS[index]), options={"reference_coefficients": coefficients[index]})
        info = env.evaluate_physical_coefficients(env.base_physical_coefficients)
        assert abs(info["average_gate_fidelity"] - agfs[index]) < 1e-9
    env.close()


def test_pinned_cnot_reference_is_shared_and_matches_every_cnot_run():
    with np.load(RESULTS / "contexts/cnot_test_references.npz") as payload:
        seeds, agfs = payload["seeds"], payload["analytic_agfs"]
        coefficients, common = payload["analytic_coefficients"], payload["common_coefficients"]
        common_target = payload["common_target"]
    np.testing.assert_array_equal(seeds, TEST_SEEDS)
    np.testing.assert_array_equal(coefficients, np.broadcast_to(common, coefficients.shape))
    for seed in SETTINGS["cnot_segment"]:
        rows = _rows(RESULTS / "runs/cnot_segment" / f"seed{seed}" / "evaluation/test_fidelity_by_cycle.csv")
        np.testing.assert_array_equal([float(row["kak_reference"]) for row in rows], agfs)
    env = TwoQubitWalshEnv(load_config(ROOT / "configs/cnot_segment.yaml"))
    for index in (0, 777, 2047):
        env.reset(seed=int(TEST_SEEDS[index]), options={"reference_coefficients": common})
        np.testing.assert_allclose(env.target, common_target, rtol=0, atol=1e-12)
        info = env.evaluate_physical_coefficients(env.base_physical_coefficients)
        assert abs(info["average_gate_fidelity"] - agfs[index]) < 1e-9
    env.close()


def test_shared_reference_pins_unlisted_tasks_and_rejects_other_targets(tmp_path):
    from walsh_rl.training.staged_training import generate_base_context_cache, load_reference_overrides

    overrides = load_reference_overrides(RESULTS / "contexts/cnot_test_references.npz")
    cnot = load_config(ROOT / "configs/cnot_segment.yaml")
    generate_base_context_cache(cnot, tmp_path / "cnot", {"validation": (830000, 2), "test": (920000, 2)},
                                reference_overrides=overrides)
    for split in ("validation", "test"):
        with np.load(tmp_path / "cnot" / f"{split}.npz") as payload:
            np.testing.assert_array_equal(payload["analytic_coefficients"],
                                          np.broadcast_to(overrides["common"], payload["analytic_coefficients"].shape))
    with pytest.raises(ValueError, match="another target"):
        generate_base_context_cache(load_config(ROOT / "configs/su4_segment.yaml"), tmp_path / "su4",
                                    {"validation": (830000, 1)}, reference_overrides=overrides)


def test_crab_archive_matches_its_checksums_and_recorded_hashes():
    archive = ROOT / "archive/crab"
    listed = {}
    for line in (archive / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    files = {str(path.relative_to(archive)) for path in archive.rglob("*") if path.is_file()}
    assert set(listed) == files - {"SHA256SUMS", "README.md"}
    for name, digest in listed.items():
        assert _sha256(archive / name) == digest
    # SHA-256 the research repository recorded for the frozen snapshot used by both CRAB runs
    assert listed["reference_root/source/scripts/crab/crab.py"].startswith("91ebdb54e1e9aaed")
    assert listed["reference_root/source/scripts/exchange_grape.py"].startswith("7cbb06401bfca39e")
    # the snapshot's own record of its 33 source files
    recorded = json.loads((archive / "reference_root/provenance.json").read_text(encoding="utf-8"))["source_hashes"]
    source = {name.removeprefix("reference_root/source/"): digest for name, digest in listed.items()
              if name.startswith("reference_root/source/")}
    assert len(recorded) == 33 and source == recorded


def test_detuning_contexts_are_the_original_fig7_tasks():
    from walsh_rl.training.staged_training import ContextDataset

    contexts = RESULTS / "detuning/su4_segment_seed17/contexts"
    assert _sha256(contexts / "test.npz").startswith("c1bbc04c")
    rows = _rows(RESULTS / "detuning/su4_segment_seed17/test_fidelity_by_bin.csv")
    dataset = ContextDataset(contexts, "test")
    assert dataset.size == len(rows) == 16000
    with np.load(contexts / "test.npz") as payload:
        np.testing.assert_array_equal(payload["seeds"], [int(row["context_seed"]) for row in rows])
        detunings = np.abs(payload["noise"][:, :2])
    binning = json.loads((RESULTS / "detuning/su4_segment_seed17/binning.json").read_text(encoding="utf-8"))
    bins = np.array([int(row["detuning_bin"]) for row in rows])
    assert np.bincount(bins).tolist() == [binning["tasks_per_bin"]] * binning["num_bins"]
    # both qubit detunings of a task lie in its bin
    np.testing.assert_array_equal(np.floor(detunings / binning["width_rad_s"]), np.stack([bins, bins], axis=1))


def test_kak_factor_signs_do_not_change_the_noiseless_gate():
    config = load_config(ROOT / "configs/su4_segment.yaml")
    config["noise"] = {"enabled": False}
    env = TwoQubitWalshEnv(config)
    env.reset(seed=920000)
    pulses = []
    for signs in ((1, 1, 1, 1), (-1, 1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, -1)):
        pulses.append(kak_exchange_coefficients(config, env.target, env.initial, factor_signs=signs))
        assert env.evaluate_physical_coefficients(pulses[-1])["average_gate_fidelity"] > 1 - 1e-12
    assert not np.allclose(pulses[0], pulses[1])
    env.close()


def test_headline_numbers_of_the_paper():
    su4 = _cycle_ten("su4_segment")
    assert round(su4.mean(), 3) == 0.989 and round(su4.std(), 4) == 0.0284
    assert round(_cycle_ten("cnot_segment").mean(), 3) == 0.992
    kak = np.array([float(row["kak_reference"]) for row in _rows(RESULTS / "benchmarks/su4/grape.csv")])
    assert round(kak.mean(), 3) == 0.767 and round(kak.std(), 3) == 0.179
    for target, method, expected in (("su4", "grape", 0.953), ("su4", "crab", 0.927)):
        values = [float(row["heldout_fidelity"]) for row in _rows(RESULTS / "benchmarks" / target / f"{method}.csv")]
        assert round(float(np.mean(values)), 3) == expected
    errors = {setting: 1 - _cycle_ten(setting).mean() for setting in ("su4_segment", "su4_global", "su4_fidelity")}
    reduction = 100 * (1 - errors["su4_segment"] / errors["su4_fidelity"])
    assert round(reduction, 1) == 65.5
    assert round(_cycle_ten("su4_global").mean(), 3) == 0.976
    assert round(100 * (1 - errors["su4_segment"] / errors["su4_global"]), 1) == 53.8
    assert round(100 * (1 - errors["su4_global"] / errors["su4_fidelity"]), 1) == 25.4


def test_figure_script_renders_from_results(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/make_paper_figures.py"), "--output", str(tmp_path),
                    "--formats", "pdf"], check=True, capture_output=True, text=True)
    for stem in ("fig2_training_curve", "fig3_su4_infidelity", "fig4_cnot_infidelity",
                 "fig5_observation_ablation", "fig6_inference_cycles", "fig7_detuning_robustness"):
        assert (tmp_path / f"{stem}.pdf").stat().st_size > 0
    numbers = json.loads((tmp_path / "data/paper_numbers.json").read_text(encoding="utf-8"))
    su4 = numbers["table1_and_figs3_4"]["su4"]
    assert round(su4["rl_mean_infidelity_reduction_vs_grape_percent"], 1) == 77.0
    assert round(su4["rl_mean_infidelity_reduction_vs_crab_percent"], 1) == 85.1
    assert round(numbers["table1_and_figs3_4"]["cnot"]["rl_mean_infidelity_reduction_vs_grape_percent"], 1) == 88.3

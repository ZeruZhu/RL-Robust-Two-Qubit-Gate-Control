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


def test_pinned_su4_references_match_every_su4_run():
    with np.load(RESULTS / "contexts/su4_test_references.npz") as payload:
        seeds, agfs, signs = payload["seeds"], payload["analytic_agfs"], payload["factor_signs"]
    np.testing.assert_array_equal(seeds, TEST_SEEDS)
    assert set(np.unique(signs)) <= {-1, 1}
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

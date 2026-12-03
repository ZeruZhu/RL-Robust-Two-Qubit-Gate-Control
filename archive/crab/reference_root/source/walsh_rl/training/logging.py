"""Run-output helpers for baselines and training scripts."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import dump_config


def make_run_dir(base_dir: str | Path, name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(base_dir) / f"{name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_json(data: dict, path: str | Path) -> None:
    serializable = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif isinstance(value, np.generic):
            serializable[key] = value.item()
        else:
            serializable[key] = value
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)


def append_metric_row(path: str | Path, row: dict) -> None:
    path = Path(path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_baseline_outputs(run_dir: Path, config: dict, result: dict) -> None:
    dump_config(config, run_dir / "config.yaml")
    summary = {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}
    save_json(summary, run_dir / "eval_summary.json")
    append_metric_row(
        run_dir / "metrics.csv",
        {
            "step": 0,
            "fidelity": result["final_fidelity"],
            "average_gate_fidelity": result["average_gate_fidelity"],
        },
    )
    if "physical_coefficients" in result:
        np.save(run_dir / "pulse_coefficients.npy", result["physical_coefficients"])
    if "analytic_coefficients" in result:
        np.save(run_dir / "analytic_coefficients.npy", result["analytic_coefficients"])
    if "normalized_actions" in result:
        np.save(run_dir / "normalized_actions.npy", result["normalized_actions"])
    if "pulse_time_bins" in result:
        np.save(run_dir / "pulse_time_bins.npy", result["pulse_time_bins"])
    elif "segment_time" in config and "num_time_bins" in config:
        segment_count = (
            7
            if config.get("control_model") in {"kak_exchange_27", "kak_exchange_detuning_33", "kak_exchange_33"}
            else 3
        )
        total_time = segment_count * float(config["segment_time"])
        np.save(
            run_dir / "pulse_time_bins.npy",
            np.linspace(0.0, total_time, segment_count * int(config["num_time_bins"]) + 1),
        )
    elif "final_time" in config and "num_time_bins" in config:
        np.save(
            run_dir / "pulse_time_bins.npy",
            np.linspace(0.0, float(config["final_time"]), int(config["num_time_bins"]) + 1),
        )
    if "final_operator" in result:
        np.save(run_dir / "final_operator.npy", result["final_operator"])
    if "noise_params" in result:
        np.save(run_dir / "noise_samples.npy", result["noise_params"])
    if "target_unitaries" in result:
        np.save(run_dir / "target_unitaries.npy", result["target_unitaries"])
    if "initial_unitaries" in result:
        np.save(run_dir / "initial_unitaries.npy", result["initial_unitaries"])
    if "eval_pulse_coefficients" in result:
        np.save(run_dir / "eval_pulse_coefficients.npy", result["eval_pulse_coefficients"])
    if "eval_control_error_coefficients" in result:
        np.save(run_dir / "eval_control_error_coefficients.npy", result["eval_control_error_coefficients"])
    if "eval_effective_pulse_coefficients" in result:
        np.save(run_dir / "eval_effective_pulse_coefficients.npy", result["eval_effective_pulse_coefficients"])
    if "eval_final_fidelities" in result:
        np.save(run_dir / "eval_final_fidelities.npy", result["eval_final_fidelities"])
    if "eval_average_gate_fidelities" in result:
        np.save(run_dir / "eval_average_gate_fidelities.npy", result["eval_average_gate_fidelities"])
    if "canonical_parameters" in result:
        np.save(run_dir / "canonical_parameters.npy", result["canonical_parameters"])
    if "exchange_coefficients" in result:
        np.save(run_dir / "exchange_coefficients.npy", result["exchange_coefficients"])

#!/usr/bin/env python
"""Draw Figs. 2-7 of the paper and their statistics from the released results.

    python scripts/make_paper_figures.py            # writes figures/paper/

Inputs are the per-task CSV files under results/ (no PyTorch, no simulation).
Every number behind a figure is also written to figures/paper/data/, and the
headline numbers of the paper are collected in figures/paper/data/paper_numbers.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "segment_projection": "Segment projection", "global_projection": "Global projection",
    "fidelity_only": "Fidelity-only", "grape": "GRAPE", "crab": "CRAB", "kak": "KAK reference",
}
FIGURES = {
    "training": "fig2_training_curve", "su4": "fig3_su4_infidelity", "cnot": "fig4_cnot_infidelity",
    "ablation": "fig5_observation_ablation", "cycles": "fig6_inference_cycles",
    "detuning": "fig7_detuning_robustness",
}
OBSERVATION = {"su4_segment": "segment_projection", "su4_global": "global_projection",
               "su4_fidelity": "fidelity_only"}


# ----------------------------------------------------------------------------- data

def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_setting(results: Path, setting: str) -> dict:
    """Per-task fidelities of every training run of one setting, paired by task."""
    runs = sorted((results / "runs" / setting).glob("seed*"), key=lambda path: int(path.name[4:]))
    seeds, fidelity, contexts, baseline = [], [], None, None
    for run in runs:
        rows = read_csv(run / "evaluation/test_fidelity_by_cycle.csv")
        columns = sorted((int(key.split("_")[1]) for key in rows[0] if key.startswith("cycle_")))
        values = np.array([[float(row[f"cycle_{cycle}"]) for cycle in columns] for row in rows])
        tasks = np.array([int(row["context_seed"]) for row in rows])
        kak = np.array([float(row["kak_reference"]) for row in rows])
        if contexts is None:
            contexts, baseline = tasks, kak
        np.testing.assert_array_equal(tasks, contexts)
        np.testing.assert_allclose(kak, baseline, rtol=0, atol=1e-12)
        assert np.all(np.diff(values, axis=1) >= 0) and np.all(values[:, 0] >= kak)
        seeds.append(int(run.name[4:]))
        fidelity.append(values)
    return dict(seeds=seeds, contexts=contexts, baseline=baseline, fidelity=np.stack(fidelity))


def stage_schedule(run: Path) -> tuple[list[str], int, int]:
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    stages = list(config["fidelity_only_eight_agent"]["stage_order"])
    proposals = sum(16 if stage.startswith("alpha_") else 4 for stage in stages)
    return stages, int(config["fidelity_only_training"]["stage_episodes"]), proposals


def summary(values) -> dict:
    values = np.atleast_2d(values)
    assert np.isfinite(values).all()
    return dict(n=values.size, mean=float(values.mean()), sd=float(values.std()),
                median=float(np.median(values)), p10=float(np.quantile(values, .1)),
                min=float(values.min()), fraction_at_least_0p99=float(np.mean(values >= .99)),
                training_seed_count=len(values), tasks_per_seed=values.shape[1],
                std_of_seed_mean_fidelity=float(values.mean(axis=1).std()))


# ----------------------------------------------------------------------------- style

def configure(style: dict) -> str:
    supplied = os.environ.get("PAPER_FONT_PATH")
    if supplied:
        root = Path(supplied).expanduser()
        for path in sorted(root.iterdir()) if root.is_dir() else [root]:
            if path.suffix.lower() in (".ttf", ".otf", ".ttc"):
                font_manager.fontManager.addfont(str(path))
    family = None
    for candidate in [style["font_family"], *style["fallback_font_families"]]:
        try:
            font_manager.findfont(font_manager.FontProperties(family=candidate), fallback_to_default=False)
        except ValueError:
            continue
        family = candidate
        break
    if family is None:
        raise RuntimeError("none of the configured font families is installed")
    if family != style["font_family"]:
        warnings.warn(f"{style['font_family']} is not installed; using {family}. "
                      "Set PAPER_FONT_PATH to match the paper's lettering.", stacklevel=2)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [family], "font.size": style["font_size_pt"],
        "axes.labelsize": style["font_size_pt"], "legend.fontsize": style["font_size_pt"],
        "xtick.labelsize": style["tick_size_pt"], "ytick.labelsize": style["tick_size_pt"],
        "text.usetex": False, "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": family + ":italic", "mathtext.bf": family + ":bold",
        "mathtext.sf": family, "mathtext.cal": family, "mathtext.fallback": "stixsans",
        "lines.linewidth": style["main_linewidth_pt"], "lines.markersize": 2.4,
        "axes.linewidth": style["aux_linewidth_pt"], "axes.spines.right": False,
        "axes.spines.top": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path", "savefig.facecolor": "white", "savefig.bbox": None,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.minor.width": .4, "ytick.minor.width": .4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })
    return family


def save_figure(fig, output: Path, stem: str, style: dict, formats: tuple[str, ...]) -> list[str]:
    assert np.isclose(fig.get_figwidth() * 25.4, style["width_mm"])
    written = []
    for extension in formats:
        path = output / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches=None, **({"dpi": 240} if extension == "png" else {}))
        written.append(path.name)
    plt.close(fig)
    return written


def axis_grid(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dddddd", linewidth=.35, alpha=.7)


# ----------------------------------------------------------------------------- figures

def plot_training(results: Path, output: Path, style: dict, formats) -> list[str]:
    """Fig. 2: validation infidelity during the eight training stages (segment projection, SU(4))."""
    runs = sorted((results / "runs/su4_segment").glob("seed*"), key=lambda path: int(path.name[4:]))
    stages, _, _ = stage_schedule(runs[0])
    keys, means, deviations, x = None, [], [], None
    validation_contexts = None
    for run in runs:
        rows, cumulative, offset = [], [], 0
        for stage in stages:
            curve = read_csv(run / "stages" / stage / "validation_curve.csv")
            summary_json = json.loads((run / "stages" / stage / "stage_summary.json").read_text())
            for row in curve:
                rows.append((stage, int(row["training_episode"]), row))
                cumulative.append(offset + int(row["training_episode"]))
            offset += int(summary_json["training_episodes"])
        run_keys = [(stage, episode) for stage, episode, _ in rows]
        keys = keys or run_keys
        assert run_keys == keys
        x = np.array(cumulative) if x is None else x
        means.append([1 - float(row["final_average_gate_fidelity"]) for _, _, row in rows])
        deviations.append([float(row["final_average_gate_fidelity_std"]) for _, _, row in rows])
        validation_contexts = int(rows[0][2]["eval_episodes"])
    means, deviations = np.array(means), np.array(deviations)
    mean, std = means.mean(axis=0), deviations.mean(axis=0)
    lower, upper = mean - std, mean + std
    limits = (.01, .3)
    displayed_lower = np.maximum(lower, limits[0])
    color = style["colors"]["segment_projection"]
    fig, ax = plt.subplots(figsize=(style["width_mm"] / 25.4, 2.7))
    fig.subplots_adjust(left=.21, right=.96, bottom=.19, top=.80)
    ax.fill_between(x / 1000, displayed_lower, upper, color=color, alpha=.15, linewidth=0,
                    label=r"Mean $\pm$ 1 standard deviation")
    ax.plot(x / 1000, upper, color=color, alpha=.5, linewidth=style["aux_linewidth_pt"])
    ax.plot(x / 1000, mean, color=color, label="Mean")
    ticks = [0]
    for stage in stages:
        selected = [index for index, key in enumerate(keys) if key[0] == stage]
        first, last = x[selected[0]], x[selected[-1]]
        if first:
            ax.axvline(first / 1000, color="#aaaaaa", linewidth=style["aux_linewidth_pt"], linestyle="--")
        family, basis = stage.rsplit("_", 1)
        symbol = r"\alpha" if family == "alpha" else family
        ax.text((first + last) / 2000, 1.045, rf"${symbol}_{{{basis}}}$",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom")
        ticks.append(last / 1000)
    ax.set(yscale="log", ylim=limits, xlim=(-.5, x[-1] / 1000 + .5), xticks=ticks,
           xlabel=r"Cumulative training episodes ($\times 10^3$)", ylabel=r"Validation infidelity, $1-F$")
    ax.set_yticks([.01, .03, .1, .3], labels=[r"$10^{-2}$", r"$3\times10^{-2}$", r"$10^{-1}$", r"$3\times10^{-1}$"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.14),
              ncol=2, handlelength=1.6, columnspacing=1, handletextpad=.4, borderaxespad=0)
    axis_grid(ax)
    write_csv(output / "data/fig2_training_curve.csv", [
        dict(stage=key[0], stage_episode=key[1], cumulative_episode=int(x[index]),
             training_seed_count=len(runs), validation_contexts=validation_contexts,
             mean_infidelity=float(mean[index]), mean_within_context_std=float(std[index]),
             lower_envelope=float(lower[index]), upper_envelope=float(upper[index]),
             displayed_lower_envelope=float(displayed_lower[index]),
             lower_band_clipped=bool(lower[index] < limits[0]),
             across_seed_mean_std=float(means[:, index].std()))
        for index, key in enumerate(keys)])
    return save_figure(fig, output, FIGURES["training"], style, formats)


def histogram(ax, methods: dict, settings: dict, style: dict) -> list[dict]:
    edges = np.geomspace(settings["infidelity_min"], settings["infidelity_max"], settings["bins"] + 1)
    floor = min(100 / np.atleast_2d(value).size for value in methods.values()) / 2
    rows = []
    for method, fidelity in methods.items():
        error = 1 - np.atleast_2d(fidelity)
        counts = np.array([np.histogram(run, edges)[0] for run in error])
        if not np.array_equal(counts.sum(axis=1), np.full(len(error), error.shape[1])):
            raise ValueError("histogram range omits data")
        frequencies = 100 * counts / error.shape[1]
        average = frequencies.mean(axis=0)
        ax.stairs(np.where(average > 0, average, floor), edges, baseline=None, fill=False,
                  color=style["colors"][method], linewidth=1.0, label=LABELS[method])
        rows.extend(dict(method=method, bin=index, infidelity_bin_left=float(edges[index]),
                         infidelity_bin_right=float(edges[index + 1]), count=int(counts[:, index].sum()),
                         percent=float(frequency), percent_seed_std=float(frequencies[:, index].std()),
                         training_seed_count=len(error), tasks_per_seed=error.shape[1])
                    for index, frequency in enumerate(average))
    ax.set(xscale="log", yscale="log", xlim=(edges[0], edges[-1]), ylim=(floor, 100),
           xlabel=r"Infidelity, $1-F$", ylabel="Frequency (%)")
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="minor", length=1.4)
    handles, labels = ax.get_legend_handles_labels()
    order = [index for column in range(2) for index in range(column, len(handles), 2)]
    ax.legend([handles[index] for index in order], [labels[index] for index in order],
              frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=2,
              handlelength=1.8, handletextpad=.5, columnspacing=1.4, borderaxespad=0)
    axis_grid(ax)
    return rows


def plot_benchmarks(results: Path, settings: dict, output: Path, config: dict, formats) -> dict:
    """Figs. 3 and 4 and Table 1: RL (segment projection) against GRAPE, CRAB and the KAK reference."""
    files, numbers = {}, {}
    for target, setting, figure in [("su4", "su4_segment", "fig3"), ("cnot", "cnot_segment", "fig4")]:
        values = settings[setting]
        methods = {"segment_projection": values["fidelity"][:, :, -1]}
        for name in ("grape", "crab"):
            rows = read_csv(results / "benchmarks" / target / f"{name}.csv")
            np.testing.assert_array_equal([int(row["context_seed"]) for row in rows], values["contexts"])
            np.testing.assert_allclose([float(row["kak_reference"]) for row in rows], values["baseline"],
                                       rtol=0, atol=1e-12)
            methods[name] = np.array([float(row["heldout_fidelity"]) for row in rows])
        methods["kak"] = values["baseline"]
        fig, ax = plt.subplots(figsize=(config["style"]["width_mm"] / 25.4, 2.7))
        fig.subplots_adjust(left=.17, right=.96, bottom=.20, top=.79)
        bins = histogram(ax, methods, config["histogram"], config["style"])
        write_csv(output / f"data/{figure}_{target}_histogram.csv", bins)
        table = []
        for key, fidelity in methods.items():
            row = dict(target=target, method=key, **summary(fidelity),
                       fraction_below_kak=float(np.mean(fidelity < methods["kak"])))
            if key != "segment_projection":
                row["training_seed_count"] = ""
            table.append(row)
        write_csv(output / f"data/table1_{target}_statistics.csv", table)
        rl_error = 1 - methods["segment_projection"].mean()
        numbers[target] = {
            "rl_mean_fidelity": float(methods["segment_projection"].mean()),
            "rl_sd_fidelity": float(methods["segment_projection"].std()),
            "rl_median_fidelity": float(np.median(methods["segment_projection"])),
            "training_seeds": values["seeds"],
            **{f"{key}_mean_fidelity": float(np.mean(methods[key])) for key in ("grape", "crab", "kak")},
            **{f"rl_mean_infidelity_reduction_vs_{key}_percent":
               float(100 * (1 - rl_error / (1 - np.mean(methods[key])))) for key in ("grape", "crab", "kak")},
        }
        files[target] = save_figure(fig, output, FIGURES[target], config["style"], formats)
    return files, numbers


def plot_ablation(settings: dict, output: Path, config: dict, formats):
    """Fig. 5: fidelity-only, global projection and segment projection observations (SU(4), ten cycles)."""
    methods = {OBSERVATION[setting]: settings[setting]["fidelity"][:, :, -1]
               for setting in ("su4_segment", "su4_global", "su4_fidelity")}
    fig, ax = plt.subplots(figsize=(config["style"]["width_mm"] / 25.4, 2.7))
    fig.subplots_adjust(left=.17, right=.96, bottom=.20, top=.79)
    write_csv(output / "data/fig5_ablation_histogram.csv", histogram(ax, methods, config["histogram"], config["style"]))
    cycles = settings["su4_segment"]["fidelity"].shape[2]
    write_csv(output / "data/fig5_ablation_statistics.csv", [
        dict(method=key, cycle=cycles, mean_infidelity=float(1 - np.mean(value)), **summary(value))
        for key, value in methods.items()])
    errors = {key: 1 - float(values.mean()) for key, values in methods.items()}
    comparisons = [dict(method=better, reference=reference, mean_infidelity=errors[better],
                        reference_mean_infidelity=errors[reference],
                        relative_infidelity_reduction_percent=100 * (errors[reference] - errors[better]) / errors[reference],
                        training_seed_count=len(methods[better]), reference_training_seed_count=len(methods[reference]))
                   for better, reference in [("segment_projection", "global_projection"),
                                             ("segment_projection", "fidelity_only"),
                                             ("global_projection", "fidelity_only")]]
    write_csv(output / "data/fig5_infidelity_reductions.csv", comparisons)
    numbers = {"mean_fidelity": {key: float(np.mean(value)) for key, value in methods.items()},
               "training_seeds": {OBSERVATION[key]: settings[key]["seeds"] for key in OBSERVATION},
               "relative_infidelity_reduction_percent": {
                   f"{row['method']}_vs_{row['reference']}": row["relative_infidelity_reduction_percent"]
                   for row in comparisons}}
    return save_figure(fig, output, FIGURES["ablation"], config["style"], formats), numbers


def plot_cycles(settings: dict, proposals: int, output: Path, config: dict, formats):
    """Fig. 6: mean fidelity and mean gain per inference cycle for SU(4) and CNOT (segment projection)."""
    style = config["style"]
    cycles = np.arange(settings["su4_segment"]["fidelity"].shape[2] + 1)
    costs = 1 + proposals * cycles
    fig, axes = plt.subplots(2, 1, figsize=(style["width_mm"] / 25.4, 4.8))
    fig.subplots_adjust(left=.21, right=.95, bottom=.11, top=.90, hspace=.83)
    zoom = axes[0].inset_axes([.32, .17, .65, .38])
    rows, per_run, numbers = [], [], {}
    color = style["colors"]["segment_projection"]
    for setting, label, marker, line_style in [("su4_segment", "Haar-random SU(4)", "o", "-"),
                                               ("cnot_segment", "CNOT", "s", "--")]:
        values = settings[setting]
        baseline = np.broadcast_to(values["baseline"], values["fidelity"].shape[:2])
        fidelity = np.concatenate([baseline[:, :, None], values["fidelity"]], axis=2)
        means = fidelity.mean(axis=1)
        gains = np.diff(fidelity, axis=2).mean(axis=1)
        average, gain = means.mean(axis=0), gains.mean(axis=0)
        assert np.all(gain > 0)
        for ax, xs, ys in [(axes[0], cycles, average), (zoom, cycles[1:], average[1:]), (axes[1], cycles[1:], gain)]:
            ax.plot(xs, ys, color=color, marker=marker, linestyle=line_style,
                    markerfacecolor="white" if line_style == "--" else color, markeredgewidth=.5, label=label,
                    linewidth=style["main_linewidth_pt"] if ax is not zoom else .8,
                    markersize=2.3 if ax is not zoom else 1.5)
        for index, cycle in enumerate(cycles):
            rows.append(dict(setting=setting, cycle=int(cycle), pulse_evaluations=int(costs[index]),
                             training_seed_count=len(means), tasks_per_seed=fidelity.shape[1],
                             mean_fidelity=float(average[index]),
                             std_of_seed_mean_fidelity=float(means[:, index].std()),
                             mean_fidelity_gain=0. if not index else float(gain[index - 1])))
            per_run.extend(dict(setting=setting, training_seed=seed, cycle=int(cycle),
                                pulse_evaluations=int(costs[index]), mean_fidelity=float(means[j, index]))
                           for j, seed in enumerate(values["seeds"]))
        numbers[setting] = {"mean_fidelity_by_cycle": average.tolist(), "mean_gain_by_cycle": gain.tolist()}
    axes[0].set(ylabel="Mean fidelity", ylim=(.73, 1.005))
    axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1.01, .72), handlelength=1.8)
    zoom.set(xlim=(cycles[1], cycles[-1]), ylim=(.974, .995),
             xticks=[cycles[1], cycles[len(cycles) // 2], cycles[-1]], yticks=[.975, .985, .995])
    zoom.tick_params(labelsize=style["inset_tick_size_pt"], pad=.5, length=1.5)
    axes[1].set(ylabel="Mean fidelity gain per cycle", yscale="log")
    for letter, ax in zip(("a", "b"), axes):
        ax.set(xlabel=r"Inference cycle, $C$", xlim=(cycles[0], cycles[-1]), xticks=cycles[::2])
        top = ax.secondary_xaxis("top", functions=(lambda x: 1 + proposals * x, lambda x: (x - 1) / proposals))
        top.set_xticks(costs[::2])
        top.set_xlabel(r"Pulse evaluations per task, $N_{\mathrm{fid}}$", labelpad=3)
        ax.text(-.15, 1.13, letter, transform=ax.transAxes, fontweight="bold", fontsize=style["font_size_pt"],
                ha="left", va="bottom")
        axis_grid(ax)
    write_csv(output / "data/fig6_cycle_curves.csv", rows)
    write_csv(output / "data/fig6_cycle_curves_per_seed.csv", per_run)
    return save_figure(fig, output, FIGURES["cycles"], style, formats), numbers


def plot_detuning(results: Path, output: Path, config: dict, formats):
    """Fig. 7: fidelity distribution after ten cycles in each detuning-magnitude bin."""
    style, specification = config["style"], config["detuning"]
    directory = results / "detuning/su4_segment_seed17"
    rows = read_csv(directory / "test_fidelity_by_bin.csv")
    binning = json.loads((directory / "binning.json").read_text())
    assert binning["num_bins"] == specification["detuning_bins"]
    assert np.isclose(binning["num_bins"] * binning["width_rad_s"] / binning["detuning_std"],
                      specification["magnitude_max_sigma"])
    bin_index = np.array([int(row["detuning_bin"]) for row in rows])
    fidelities = np.array([float(row["cycle_10"]) for row in rows])
    x_edges = np.linspace(0, specification["magnitude_max_sigma"], specification["detuning_bins"] + 1)
    y_edges = np.linspace(specification["fidelity_min"], specification["fidelity_max"], specification["fidelity_bins"] + 1)
    groups = [fidelities[bin_index == index] for index in range(specification["detuning_bins"])]
    counts = np.array([np.histogram(group, y_edges)[0] for group in groups])
    totals = np.array([group.size for group in groups])
    np.testing.assert_array_equal(counts.sum(axis=1), totals)
    percent = 100 * counts / totals[:, None]
    medians = np.array([np.median(group) for group in groups])
    fig, ax = plt.subplots(figsize=(style["width_mm"] / 25.4, 2.8))
    fig.subplots_adjust(left=.15, right=.80, bottom=.19, top=.95)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    mesh = ax.pcolormesh(x_edges, y_edges, np.ma.masked_equal(percent.T, 0), cmap=cmap,
                         norm=LogNorm(vmin=100 / totals.max(), vmax=100), shading="flat", rasterized=False)
    colorbar = fig.colorbar(mesh, ax=ax, pad=.025, fraction=.055, ticks=[.25, 1, 5, 25, 100])
    colorbar.ax.set_yticklabels(["0.25", "1", "5", "25", "100"])
    colorbar.set_label("Tasks in each detuning bin (%)", labelpad=3)
    centers = (x_edges[:-1] + x_edges[1:]) / 2
    ax.plot(centers, medians, color="black", linewidth=style["main_linewidth_pt"], marker="s", markersize=2.6,
            markerfacecolor="white", markeredgewidth=.5, label="Median fidelity")
    ax.set(xlim=(x_edges[0], x_edges[-1]), ylim=(y_edges[0], y_edges[-1]),
           xlabel=r"Detuning magnitude ($\sigma_\delta$)", ylabel=r"Fidelity, $F$")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=1, edgecolor="#aaaaaa",
              borderpad=.3, handlelength=1.6)
    write_csv(output / "data/fig7_detuning_bin_statistics.csv", [
        dict(detuning_bin=index, left_sigma=float(x_edges[index]), right_sigma=float(x_edges[index + 1]),
             median_fidelity=float(medians[index]), mean_fidelity=float(groups[index].mean()),
             top_fidelity_bin_left=float(y_edges[-2]), top_fidelity_bin_right=float(y_edges[-1]),
             top_fidelity_bin_percent=float(percent[index, -1]), tasks_in_bin=int(totals[index]),
             training_seed_count=1)
        for index in range(specification["detuning_bins"])])
    write_csv(output / "data/fig7_detuning_distribution.csv", [
        dict(detuning_bin=i, fidelity_bin=j, fidelity_left=float(y_edges[j]), fidelity_right=float(y_edges[j + 1]),
             count=int(counts[i, j]), percent_within_bin=float(percent[i, j]), tasks_in_bin=int(totals[i]))
        for i in range(len(counts)) for j in range(counts.shape[1])])
    numbers = {"tasks": int(fidelities.size), "training_seed": 17,
               "mean_fidelity_after_cycle_10": float(fidelities.mean()),
               "median_fidelity_by_bin": medians.tolist()}
    return save_figure(fig, output, FIGURES["detuning"], style, formats), numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper_figures.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/paper")
    parser.add_argument("--formats", default="pdf,png", help="comma-separated, e.g. pdf,svg,png")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    formats = tuple(value.strip() for value in args.formats.split(",") if value.strip())
    output = args.output
    (output / "data").mkdir(parents=True, exist_ok=True)
    font = configure(config["style"])

    settings = {name: load_setting(args.results, name)
                for name in ("su4_segment", "su4_global", "su4_fidelity", "cnot_segment")}
    first_run = sorted((args.results / "runs/su4_segment").glob("seed*"))[0]
    _, _, proposals = stage_schedule(first_run)
    for name in ("su4_global", "su4_fidelity"):
        np.testing.assert_array_equal(settings[name]["contexts"], settings["su4_segment"]["contexts"])
        np.testing.assert_allclose(settings[name]["baseline"], settings["su4_segment"]["baseline"], rtol=0, atol=1e-12)

    files = {"training": plot_training(args.results, output, config["style"], formats)}
    benchmark_files, benchmark_numbers = plot_benchmarks(args.results, settings, output, config, formats)
    files.update(benchmark_files)
    files["ablation"], ablation_numbers = plot_ablation(settings, output, config, formats)
    files["cycles"], cycle_numbers = plot_cycles(settings, proposals, output, config, formats)
    files["detuning"], detuning_numbers = plot_detuning(args.results, output, config, formats)

    numbers = {
        "note": "Computed by scripts/make_paper_figures.py from results/. Fidelity means average gate fidelity.",
        "test_tasks_per_training_seed": int(settings["su4_segment"]["contexts"].size),
        "inference_cycles": int(settings["su4_segment"]["fidelity"].shape[2]),
        "pulse_evaluations_per_cycle": proposals,
        "table1_and_figs3_4": benchmark_numbers,
        "fig5_observation_ablation": ablation_numbers,
        "fig6_inference_cycles": cycle_numbers,
        "fig7_detuning": detuning_numbers,
    }
    (output / "data/paper_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    inputs = sorted(path for path in args.results.rglob("*") if path.suffix in (".csv", ".json")
                    and "contexts" not in path.parts and path.name != "manifest.json")
    (output / "data/provenance.json").write_text(json.dumps({
        "figures": {FIGURES[key]: value for key, value in files.items()},
        "font": font,
        "config_sha256": sha256(args.config),
        "inputs_sha256": {str(path.relative_to(args.results.parent)): sha256(path) for path in inputs},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {sum(len(value) for value in files.values())} figure files and their data to {output}")


if __name__ == "__main__":
    main()

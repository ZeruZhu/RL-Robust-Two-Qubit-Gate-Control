# Reinforcement Learning for Robust Two-Qubit Gate Control

Code, trained policies and per-task results for the paper *Reinforcement
Learning for Robust Two-Qubit Gate Control* by Tong Shen, Zeru Zhu, Hyeongrak
Choi and Ji Liu. The paper uses reinforcement learning (RL) to calibrate
two-qubit gates. The controller starts from a
target-dependent KAK reference pulse and adjusts its Walsh coefficients. A
proposal is kept only when it raises the gate fidelity. At inference time the
eight trained policies are applied for several calibration cycles without any
further training.

[![Overview of reference-pulse construction, TD3 calibration, policy cycles, and segment-projection feedback](figures/method_overview/method_overview.png)](figures/method_overview/method_overview.pdf)

**Method overview (Fig. 1).** (a) One calibration proposal and the training-only
TD3 updates. (b) Eight policies form one inference cycle. (c) Two Walsh modes
parameterize the controls of a seven-segment, 210 ns pulse. (d) Directions
derived from the reference pulse relate the final channel residual to the
individual segments (segment projection). Fidelity-only and global projection
are the observation ablations. All results are numerical simulations.

## What is in this repository

| Path | Content |
| --- | --- |
| `src/walsh_rl/` | Simulator, KAK reference pulses, calibration environment, staged TD3, inference cycles, GRAPE and CRAB |
| `configs/` | One configuration per experiment setting, benchmark settings, figure style |
| `scripts/` | Context generation, training, inference, benchmarks, policy replay check, paper figures |
| `results/` | The paper's 24 training runs (validation curves, per-task test fidelities; policies of one run per setting), the detuning study and the GRAPE/CRAB results |
| `figures/` | Fig. 1 sources; `figures/paper/data/` holds the numbers behind Figs. 2-7 and Table 1 |
| `tools/` | Maintainer tools: import from the research repository, reference-pulse extraction, parity check, Fig. 1 build |
| `archive/crab/` | Verbatim code of the paper's CRAB runs: the frozen snapshot with `crab.py` that both runs imported, and the L-BFGS-B driver |
| `tests/` | Unit tests and consistency checks of the released results |
| `docs/` | [Reproduction](docs/reproduction.md), [results layout](docs/results.md), [validation](docs/validation.md), [provenance](docs/provenance.md), [reproduction gaps](docs/reproduction_gaps.md) |

## Experiment settings

Each setting has six training runs that differ only in the random seed, stored
with the same directory structure in `results/runs/<setting>/seed<N>/`. The
settings differ only in the target and in the observation given to the policies.

| Setting | Target | Observation | Used in |
| --- | --- | --- | --- |
| `su4_segment` | Haar-random SU(4) | segment projection | Figs. 2, 3, 5, 6, 7; Table 1 |
| `su4_global` | Haar-random SU(4) | global projection | Fig. 5 |
| `su4_fidelity` | Haar-random SU(4) | fidelity-only | Fig. 5 |
| `cnot_segment` | CNOT | segment projection | Figs. 4, 6; Table 1 |

The configuration files `configs/<setting>.yaml` are the exact settings used to
train these runs. Some keys keep their historical names (`fidelity_only_eight_agent`,
`fidelity_only_training`) because they are part of the signature stored in every
policy file. The observation is selected by `residual_projection`: `none` is
fidelity-only, `local_pauli` is global projection and `local_truncated_stage`
is segment projection. The policies never see the noise realization.

## Install

Python 3.11 or newer. The versions pinned in `requirements-tested.txt`, which
were used for the release checks, need Python 3.12 or newer. The release was
tested on Linux x86-64 with a CPU; the test suite also passes on macOS arm64.
Windows and GPUs were not tested.

```sh
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[train,plot,test]"
python -m pytest -q
```

## Reproduce the paper

There are three levels, from minutes to cluster time.

**1. Figures and numbers from the released results** (seconds, no PyTorch):

```sh
python scripts/make_paper_figures.py
```

This draws Figs. 2-7 into `figures/paper/` and writes every plotted number,
Table 1 and `paper_numbers.json` into `figures/paper/data/`.

**2. Re-run the released policies on the paper's test tasks** (about 6 s per task
per CPU core for ten cycles):

```sh
python scripts/prepare_contexts.py --config configs/su4_segment.yaml --split test \
    --reference-file results/contexts/su4_test_references.npz --output-dir work/contexts/su4_segment
python scripts/check_released_policies.py --run results/runs/su4_segment/seed17 \
    --contexts work/contexts/su4_segment --tasks 32 --workers 4
```

The script compares every cycle with the stored per-task fidelities. Policies
are included for one run of each setting (`seed17`, 32 files); the other runs
are listed with their policy hashes in `results/manifest.json`
([results layout](docs/results.md#policy-files)). The
`--reference-file` option pins the paper's KAK reference pulses; for
`cnot_segment` use `results/contexts/cnot_test_references.npz`. Without it the
reference pulse can differ between machines; see
[reproduction gaps](docs/reproduction_gaps.md#g1-kak-reference-sign-depends-on-the-numerical-environment).

**3. Train from scratch** (eight stages of 20,000 episodes each, per run):

```sh
python scripts/run_pipeline.py --config configs/su4_segment.yaml --run-dir outputs/su4_segment_seed17 \
    --seed 17 --cycles 10 --reference-file results/contexts/su4_test_references.npz
```

As in step 2, `--reference-file` pins the paper's KAK reference pulses of the
test tasks; for `cnot_segment` use `results/contexts/cnot_test_references.npz`.

A small end-to-end check of the same pipeline runs in a few minutes:

```sh
python scripts/run_pipeline.py --config configs/su4_segment.yaml --run-dir outputs/smoke --cycles 2 --smoke
```

[docs/reproduction.md](docs/reproduction.md) has the detuning study, GRAPE, CRAB
and all options.

## Validation

The released code reproduces the original simulations step by step, the
released policies reproduce the stored per-task results, and the figure data
match the data behind the paper's figures ([docs/validation.md](docs/validation.md)).
What could not be reproduced exactly, and why, is listed in
[docs/reproduction_gaps.md](docs/reproduction_gaps.md).

## Citation

If you use this code or data, please cite the paper. To cite the repository
itself, use [`CITATION.cff`](CITATION.cff) ("Cite this repository" on GitHub).

## Use of AI tools

Parts of the experiments, the writing of the paper and the organization of this
repository were assisted by GPT-6 Astra and Claude Opus 5.5. The authors
checked all code, results and text and take full responsibility for them.

## License

The code is released under the [MIT License](LICENSE). The data and figures
under `results/` and `figures/` are released under
[CC BY 4.0](LICENSE-DATA); please cite the paper when you use them.

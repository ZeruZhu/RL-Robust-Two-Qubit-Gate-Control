# Validation

Checks run on 2026-12-01 on Linux x86-64 with Python 3.13, NumPy 2.5.3,
SciPy 1.18.1, PyTorch 2.15 (CPU) and Matplotlib 3.11 (`requirements-tested.txt`).
Reports of the longer checks are in `docs/validation/`.

## Released code against the research code

`tools/compare_upstream.py` ran the released and the original simulator and
calibration environment (research commit `5e587d3`) side by side for all four
settings, two tasks each and two full cycles with random actions: 896 proposal
steps. Targets, noise, reference pulses and channels, observations, rewards,
retained channels and fidelities, and coefficients agreed exactly (largest
difference 0). Report: [`validation/upstream_parity.json`](validation/upstream_parity.json).

## Released results against the research results

`tools/import_experiment_results.py` checked configurations, policy hashes,
per-task results and cycle means of all 24 runs while building `results/`
([provenance](provenance.md#results)). `tests/test_release_results.py` repeats
the integrity checks on the released files.

## Released policies against the stored per-task results

`scripts/check_released_policies.py` replayed 16 evenly spaced test tasks of
each of the 24 runs for ten cycles (384 tasks; SU(4) runs with the pinned
reference pulses, 4 of the 16 tasks per SU(4) run having a pinned sign different
from the default here). These replays used the reconstructed SU(4) reference
file that this repository shipped until 2026-12-03; it agrees with the
original pulses now released to 5e-11 (relative). For the 20 runs whose policies are not released, the
replay used the research-repository files with the hashes listed in
`results/manifest.json`. The KAK reference fidelity agreed to 1.4e-15 on every
task. Largest difference over all ten cycles:

| Setting | Tasks | Largest difference | Tasks above 1e-5 |
| --- | --- | --- | --- |
| `su4_segment` | 96 | 3.8e-6 (one task 7.1e-4, see gaps G5) | 1 |
| `su4_global` | 96 | 9.6e-7 | 0 |
| `su4_fidelity` | 96 | 2.7e-6 | 0 |
| `cnot_segment` | 96 | 6.9e-10 | 0 |

All 2,048 test tasks of `su4_segment` seed 17 were also replayed. 2,040 match
the stored values to 1e-5 over all ten cycles (2,028 to 1e-6), including all 321
tasks with a pinned reference sign (largest difference 8.6e-7). Eight tasks
separate after an almost tied accept/reject decision (largest difference 6.3e-3,
gaps G5). The mean fidelity after every cycle agrees with the stored mean to
4e-6, far below the three digits quoted in the paper.

Detuning study: 40 of the 16,000 tasks, one per bin, were replayed on
2026-12-03 with the original contexts in
`results/detuning/su4_segment_seed17/contexts/`. 38 match the stored fidelity
after ten cycles to 1e-5 (34 to 1e-6). The other two differ by 1.7e-5 and
8.3e-5 through floating-point divergence (gaps G5); they differed by the same
amounts in an earlier replay with regenerated contexts once the paper's
reference sign was chosen, so the reference pulse is not the cause. That
earlier replay, before the originals were available, matched only 28 of the 40
tasks ([gaps G2](reproduction_gaps.md#g2-detuning-study-fig-7-contexts)).
On another machine the same replay matched 37 of the 40 tasks, and task
950256 differed by 4.8e-3 (stored 0.951212, replayed 0.946371), with one and
with four processes alike.
Reports: [`validation/policy_replay.json`](validation/policy_replay.json),
[`validation/original_contexts.json`](validation/original_contexts.json).

## Pinned reference pulses

Checked on 2026-12-03 on Linux x86-64 (same versions as above).
`results/contexts/su4_test_references.npz` and `cnot_test_references.npz` hold
the reference pulses of the original test contexts (`39c4455e...`,
`a38c11a1...`). In the originals, the KAK fidelity of every task equals the
stored one exactly (2,048 tasks each), and the 2,048 CNOT tasks share one pulse
and one target. Test contexts generated with `--reference-file` equal the
original files in every array: identical seeds, noise, coefficients and
commands; targets, channels and fidelities to 6e-15.

Policy replay of the `cnot_segment` seed-17 policies on 32 test tasks with the
pinned CNOT pulse matches the stored values to 1.3e-9 over all ten cycles. On
this machine the default CNOT pulse differs from the paper's in coefficient 25
(by 0.24) but gives the same channel, and replay with it matches equally well.
On macOS 15.7 arm64 (Python 3.13, NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.15,
CPU), where the default pulse differs more (gaps G1), test contexts generated
with both files also equal the originals (to 6e-15). There, replay of the
seed-17 policies on 16 test tasks matches the stored values to 1.2e-10 for CNOT
and to 1e-8 on 15 of 16 SU(4) tasks; the last one (task 921365) differs by
1.6e-5 after cycle 2 through floating-point divergence (gaps G5), with the
regenerated and with the original context file alike. Report:
[`validation/original_contexts.json`](validation/original_contexts.json).

## CRAB source snapshot

The SHA-256 of the frozen `crab.py` imported by both CRAB runs, as recorded in
the research repository, equals that of the research file at `5e587d3`. The
snapshot's source directory, copied from the cluster on 2026-12-03, matches the
33 hashes in its `provenance.json`; the four `walsh_rl` modules that `crab.py`
uses through `exchange_grape.py` are identical to those of `5e587d3` (gaps G7).
Run in its own environment with its own `walsh_rl` copy, the original `crab.py`
and the runs' `continuous_adjoint.py` gave the values in
`tests/data/crab_original_reference.npz`: Fourier frequencies, projected
coefficients, channels, robust objective, adjoint gradient and projection
pullback for random coefficients on two of the paper's SU(4) detuning tasks and
the CNOT task. The released `walsh_rl.benchmarks` reproduces all of them
exactly on Linux x86-64. On macOS 15.7 arm64 they agree to 3e-15, except the
projection pullback, a central difference with step 1e-6, which agrees to
4.5e-12. `tests/test_benchmarks.py` checks them to 1e-13 (the pullback to
1e-9) on every run ([provenance](provenance.md#crab-source)).

## Figures and tables

`scripts/make_paper_figures.py` writes the numbers behind Figs. 2-7 and Table 1.
They were compared with the corresponding CSV files of the research repository
(`paper_figures/data/` at `5e587d3`, the data of the paper's figures): training
curve, three histogram tables, both Table 1 files, ablation statistics and
reductions, cycle curves (pooled and per seed), and both detuning tables.
Largest difference 2.2e-16 over all 12 tables. The numbers quoted in the paper
(Table 1, the comparisons with GRAPE, CRAB and KAK, and the observation
ablation) are checked against the released data in `tests/test_release_results.py`.

## Tests and workflow

`python -m pytest -q`: 39 tests pass on Linux x86-64 and on macOS 15.7 arm64
(2026-12-03), covering Walsh functions, channel propagation, the KAK
construction and its sign choice, the pinned SU(4) and CNOT reference pulses
and their original files, the Fig. 7 contexts, projections and their null
directions, stage dimensions, accept/reject updates, GRAPE and CRAB dynamics
and gradients, agreement of CRAB with the original snapshot code, training
resume, CLI safety, result integrity and the figure script. The smoke pipeline (`run_pipeline.py --smoke`) trains all eight
stages on tiny data and evaluates two cycles.

## Not verified

- Full retraining of any reported run (statistical agreement only, see gaps G1).
- Re-running GRAPE and CRAB on all 2,048 tasks.
- GPU execution and installation on Windows. On macOS only the test suite and
  the reference-pulse checks above were run.

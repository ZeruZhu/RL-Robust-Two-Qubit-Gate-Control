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
from the default here). For the 20 runs whose policies are not released, the
replay used the research-repository files with the hashes listed in
`results/manifest.json`. The KAK reference fidelity agreed to 1.4e-15 on every
task. Largest difference over all ten cycles:

| Setting | Tasks | Largest difference | Tasks above 1e-5 |
| --- | --- | --- | --- |
| `su4_segment` | 96 | 3.8e-6 (one task 7.1e-4, see gaps G6) | 1 |
| `su4_global` | 96 | 9.6e-7 | 0 |
| `su4_fidelity` | 96 | 2.7e-6 | 0 |
| `cnot_segment` | 96 | 6.9e-10 | 0 |

All 2,048 test tasks of `su4_segment` seed 17 were also replayed. 2,040 match
the stored values to 1e-5 over all ten cycles (2,028 to 1e-6), including all 321
tasks with a pinned reference sign (largest difference 8.6e-7). Eight tasks
separate after an almost tied accept/reject decision (largest difference 6.3e-3,
gaps G6). The mean fidelity after every cycle agrees with the stored mean to
4e-6, far below the three digits quoted in the paper.

Detuning study: 40 of the 16,000 tasks, one per bin, were replayed with
regenerated detuning contexts. 28 match the stored fidelity after ten cycles to
1e-5. Eleven of the other twelve match (to 8e-5 or better) once the KAK
reference sign is chosen as in the paper, and one differs by 1.7e-5 through
floating-point divergence ([gaps G2](reproduction_gaps.md#g2-detuning-study-fig-7-is-only-reproducible-statistically)). Report: [`validation/policy_replay.json`](validation/policy_replay.json).

## Pinned SU(4) reference pulses

For all 2,048 SU(4) test tasks, exactly one sign pattern of the four SU(2)
factors reproduces the stored KAK fidelity (largest difference 5.1e-15); 321
tasks need a sign different from the default decomposition on this machine.
Test contexts generated with `--reference-file` reproduce all 2,048 stored KAK
fidelities, with targets and noise identical to unpinned generation.

## Figures and tables

`scripts/make_paper_figures.py` writes the numbers behind Figs. 2-7 and Table 1.
They were compared with the corresponding CSV files of the research repository
(`paper_figures/data/` at `5e587d3`, the data of the paper's figures): training
curve, three histogram tables, both Table 1 files, ablation statistics and
reductions, cycle curves (pooled and per seed), and both detuning tables.
Largest difference 2.2e-16 over all 12 tables. The headline numbers are checked
against the paper in `tests/test_release_results.py`; the three ablation numbers
that differ are listed in [reproduction gaps, G3](reproduction_gaps.md#g3-paper-text-quotes-older-ablation-numbers).

## Tests and workflow

`python -m pytest -q`: 33 tests pass, covering Walsh functions, channel
propagation, the KAK construction and its sign choice, projections and their
null directions, stage dimensions, accept/reject updates, GRAPE and CRAB
dynamics and gradients, training resume, CLI safety, result integrity and the
figure script. The smoke pipeline (`run_pipeline.py --smoke`) trains all eight
stages on tiny data and evaluates two cycles.

## Not verified

- Full retraining of any reported run (statistical agreement only, see gaps G1).
- Re-running GRAPE and CRAB on all 2,048 tasks.
- GPU execution and installation on Windows or macOS for this release.

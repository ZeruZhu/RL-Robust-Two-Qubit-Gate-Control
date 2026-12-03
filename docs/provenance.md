# Provenance

## Sources

- Research repository: <https://github.com/ZeruZhu/RL_Quantum_Gate_Control>
- Branch `paper-experiments-20261014`, commit `5e587d39dc39c8c72a9dda22559cd17892e73dd3`
- Directory `function_basis_rl/walsh_reproduction/`
- Release assembled on 2026-12-01.

The research repository is unchanged. `docs/source_manifest.json` maps every
extracted source file to its place here, with SHA-256 hashes on both sides.

## Results

`tools/import_experiment_results.py --source <research checkout> --output results`
builds `results/` from the research repository. It takes the run list from the
figure snapshot of the research repository (`paper_figures/guide_figure_sources.json`
and `paper_figures/data/guide_snapshot/`), and for every run it checks that

- the configuration of every stage equals `configs/<setting>.yaml` apart from the training seed,
- the environment signature stored in every policy equals that configuration,
- the policy hashes equal those recorded with the test evaluation,
- the per-task test fidelities reproduce the recorded cycle means to 1e-12
  (for `su4_segment` seeds 29 and 43, whose ten-cycle summary was not committed,
  cycles 1-5 are checked against the five-cycle summary to 1e-5),
- the KAK reference fidelities agree across all runs and with the benchmark files,
- the GRAPE and CRAB fidelities equal the figure snapshot.

It copies the policy files of training seed 17 only and records the others
(path, SHA-256, source file) under `policies_not_in_repository` in
`results/manifest.json`.

Two kinds of files come from the cluster, because the research repository
never held them; they were copied on 2026-12-03 and are listed in
`results/manifest.json` with the path and SHA-256 of the original:

- `results/contexts/{su4,cnot}_test_references.*`: the KAK reference pulses of
  the test tasks, taken by `tools/extract_test_references.py` from the original
  test contexts (`contexts/base/test.npz` of the `su4_segment` and
  `cnot_segment` seed-17 runs) and checked against the stored KAK fidelities
  ([reproduction](reproduction.md#7-pinned-reference-pulses)). Run the tool
  again whenever the import tool has rewritten `results/manifest.json`.
- `results/detuning/su4_segment_seed17/contexts/`: the test contexts of the
  detuning study (Fig. 7), unchanged.

| Setting | Seed | Research run directory (under `RL_results/`) |
| --- | --- | --- |
| `su4_segment` | 17 | `coworker_fidelity_localtrunc_reproduction_20260907` |
| `su4_segment` | 29, 43 | `coworker_projection_ablation_seed_sweep_20261009/localtrunc_seed<N>` |
| `su4_segment` | 61, 73, 101 | `localtrunc_su4_cnot_seed_sweep_20261015/su4_seed<N>` |
| `su4_global` | 17 | `coworker_projection_ablation_seed_sweep_20261009/direct_local6_seed17` |
| `su4_global` | 29, 43, 61, 73, 101 | `six_seed_completion_20261119/global_seed<N>` |
| `su4_fidelity` | 17 | `coworker_fidelity_only_reproduction_20260903` |
| `su4_fidelity` | 29, 43, 61, 73, 101 | `six_seed_completion_20261119/fidelityonly_seed<N>` |
| `cnot_segment` | 17 | `coworker_localtrunc_cnot_d5e6_nullguard_20260917` |
| `cnot_segment` | 29, 43, 61, 89, 101 | `localtrunc_su4_cnot_seed_sweep_20261015/cnot_seed<N>` |

The exact source directory of every run and of its evaluation is recorded in
`results/runs/<setting>/seed<N>/evaluation/summary.json`, and every source file
with its hash in `results/manifest.json`.

## CRAB source

The two paper CRAB runs (`20261014_robust_K2_lbfgs300_su4_20261014` and
`..._cnot_20261014` in the research repository) ran
an L-BFGS-B driver that imported its Fourier pulse and continuous Lindblad
propagation (`crab.py`) not from the research checkout but from a frozen
snapshot on the cluster,
`GRAPE/outputs/crab/20261007_222317_continuous_robust_K2_K4_n1600/source/`,
which carries its own copy of the `walsh_rl` package. The released
`walsh_rl.benchmarks` implements the same code: `fourier` (pulse and dynamics,
from `crab.py`, without the Nelder-Mead simplex of the snapshot's preliminary
runs), `grape` (the dynamics `crab.py` imports from `exchange_grape.py`), and
`crab` and `continuous_adjoint` (the L-BFGS-B driver of the paper runs).

The snapshot was copied from the cluster on 2026-12-03. Its 33 source files
match the hashes in its own `provenance.json`; 31 equal the research files at
`5e587d3`, and two older modules that the CRAB code does not import differ. Run
in its own environment, the original `crab.py` with the runs'
`continuous_adjoint.py` produced `tests/data/crab_original_reference.npz`
(Fourier frequencies, projected coefficients, channels, robust objective and
gradient for random coefficients on two Fig. 7 SU(4) tasks and the CNOT task);
the released code reproduces every value exactly on Linux x86-64 and to
roundoff on macOS arm64 (`tests/test_benchmarks.py`). Release `v1.0.0` keeps a verbatim copy of the
snapshot and the driver under `archive/crab/`; later versions do not.

| Original file | SHA-256 |
| --- | --- |
| snapshot `scripts/crab/crab.py` | `91ebdb54e1e9aaede62ee1cec473aae1cd8f0b032e21b54978289a3cf68f07f6` |
| snapshot `scripts/exchange_grape.py` | `7cbb06401bfca39e7fd8b727bc4ddbcdc298d05d866567796ae47c0418c78183` |
| snapshot `scripts/crab/run_crab_slurm.sh` | `c07c5992041dc146871098e92b712f6ce6a22773d0e4cd4f1475916e937924c1` |
| snapshot `provenance.json` (hashes of all 33 source files) | `deb9213ed2f84588f8127240f5db8cff5d532dd84f72b5f12c7b91ef5f61c042` |
| snapshot `validation.json` | `ed34143449a9a7c5e869868bded4922414e9728c2f48dce887b94a056adfaa0e` |
| run `source/crab_lbfgs.py` | `4ad58a4bed18cdedc5086b2b47007ef9ecd46ccbed4628dbc2a6b870cb8ac5ac` |
| run `source/continuous_adjoint.py` | `e05125a7bd64655b0dfba1de38e15b31c0f1484e4daf487a07f8130bf505f364` |

The SHA-256 of `crab.py`, `run_crab_slurm.sh` and `exchange_grape.py` are also
recorded in `RL_results/paper_results_20261014/manifest.json` of the research
repository, and those of the driver files in each run's `provenance.json`.

## Code changes relative to the research code

- Only the model used in the paper is kept: the seven-segment, 27-control
  exchange pulse with two Walsh modes, the exchange-compiled KAK reference, the
  eight-stage TD3 calibration with accept/reject updates, and the three
  observations. Earlier control models, observation modes, update modes and
  single-qubit experiments are removed. Removed options are rejected with an
  error instead of being ignored.
- Modules are renamed so that names describe what they do:

  | Research module | Here |
  | --- | --- |
  | `walsh_rl/fidelity_only_controls.py` | `walsh_rl/calibration_controls.py` |
  | `walsh_rl/envs/fidelity_only_multi_agent_env.py` | `walsh_rl/envs/calibration_env.py` |
  | `walsh_rl/training/fidelity_only_multi_agent.py` | `walsh_rl/training/staged_training.py` |
  | `walsh_rl/training/fidelity_only_cycles.py` | `walsh_rl/training/inference_cycles.py` |
  | `walsh_rl/training/fidelity_only_td3.py` | `walsh_rl/training/td3.py` |
  | `scripts/prepare_fidelity_only_contexts.py` | `scripts/prepare_contexts.py` |
  | `scripts/train_fidelity_only_stage.py` | `scripts/train_stage.py` |
  | `scripts/evaluate_fidelity_only_cycles.py` | `scripts/evaluate_cycles.py` |
  | `scripts/evaluate_fidelity_only_cycle_shard.py` | `scripts/evaluate_cycle_shard.py` |
  | `scripts/prepare_binned_detuning_contexts.py` | `scripts/prepare_detuning_contexts.py` |
  | `scripts/plot_paper_guide.py`, `paper_guide_data.py` | `scripts/make_paper_figures.py` |

  Class and function names follow (`CalibrationEnv`, `STAGE_ORDER`,
  `ContextDataset`, ...). Configuration keys and values are not renamed,
  because they enter the environment signature stored in every released
  policy: `fidelity_only_eight_agent`, `fidelity_only_training`, the
  `residual_projection` values and `kak_exchange_basis_convention:
  coworker_exchange_compiled` keep their research names.
- Configurations are renamed after the setting (`su4_segment.yaml`, ...);
  numerical values are unchanged. Two keys without effect (`horizon_end`,
  `disable_analytic_reference`) are dropped.
- The CUDA random-state fix of the research commit `5e587d3` is included.
- A target override of the cycle evaluator, not used for any result, is removed.
- New: pinned reference pulses (`--reference-file`, `factor_signs`), the policy
  replay check, the figure script reading `results/`, the benchmark CLI that
  takes explicit contexts, the pipeline wrapper, and the tests.
- GRAPE and CRAB numerical kernels are separated from the cluster launchers.

`tools/compare_upstream.py` confirms that the released simulator and
calibration environment behave exactly like the research code
([validation](validation.md)).

## Overview figure

The TikZ sources in `figures/method_overview/source/` were copied unchanged
from the project's overview figure on 2026-11-20 and are built with
`tools/build_overview.py`.

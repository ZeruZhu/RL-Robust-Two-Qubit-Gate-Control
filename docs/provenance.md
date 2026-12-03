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

Three kinds of files come from the cluster, because the research repository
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
- `archive/crab/reference_root/`: the frozen snapshot directory that both
  CRAB runs imported their Fourier and dynamics code from, with its own record
  of hashes and checks ([archive README](../archive/crab/README.md)). The
  L-BFGS-B driver of the two runs, next to it in `archive/crab/lbfgs/`, comes
  from the research repository.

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

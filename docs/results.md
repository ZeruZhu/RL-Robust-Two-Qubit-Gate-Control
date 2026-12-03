# Released results

`results/` holds everything behind Figs. 2-7 and Table 1 of the paper, taken
from the research repository (branch `paper-experiments-20261014`, commit
`5e587d3`) by `tools/import_experiment_results.py`. `results/manifest.json`
records the SHA-256 of every file and the research-repository files it was
derived from; `tests/test_release_results.py` checks both.

```text
results/
  runs/<setting>/seed<N>/              one training run (24 in total)
    config.yaml                        configs/<setting>.yaml with this training seed
    stages/<stage>/                    alpha_0, alpha_1, g_0, g_1, x_0, x_1, y_0, y_1
      policy.pt                        selected actor (PyTorch state dict, weights-only); seed 17 only
      policy_metadata.json             checkpoint episode and its validation summary
      stage_summary.json               training and test summary of the stage
      validation_curve.csv             validation every 1,000 episodes (256 tasks)
    evaluation/
      test_fidelity_by_cycle.csv       2,048 test tasks: KAK reference and fidelity after cycles 1-10
      summary.json                     means per cycle, policy hashes, source directories
  detuning/su4_segment_seed17/
    test_fidelity_by_bin.csv           16,000 tasks: detuning bin and fidelity after ten cycles
    binning.json                       bin definition and task seeds
    summary.json
    contexts/                          the 16,000 original test tasks (test.npz, 55 MB), metadata.json, env_config.yaml
  benchmarks/{su4,cnot}/{grape,crab}.csv   per-task held-out fidelity of GRAPE and CRAB
  contexts/su4_test_references.npz     pinned KAK reference pulses of the SU(4) test tasks
  contexts/su4_test_references.json    original file and checks
  contexts/cnot_test_references.npz    the KAK reference pulse shared by all CNOT tasks
  contexts/cnot_test_references.json   original file and checks
  manifest.json
```

## Settings and runs

| Setting | Target | Observation | Training seeds |
| --- | --- | --- | --- |
| `su4_segment` | Haar-random SU(4) | segment projection | 17, 29, 43, 61, 73, 101 |
| `su4_global` | Haar-random SU(4) | global projection | 17, 29, 43, 61, 73, 101 |
| `su4_fidelity` | Haar-random SU(4) | fidelity-only | 17, 29, 43, 61, 73, 101 |
| `cnot_segment` | CNOT | segment projection | 17, 29, 43, 61, 89, 101 |

These are all runs that had finished training and test evaluation at commit
`5e587d3`, and the same runs used for the paper's figures. Two runs that had
not finished training were left out (`su4_segment` seed 89 and `cnot_segment`
seed 73); `manifest.json` lists them.

All runs of a target are evaluated on the same 2,048 test tasks (task seeds
920000-922047), so results are paired task by task across settings and with
GRAPE, CRAB and the KAK reference. "Fidelity" is the average gate fidelity of
the simulated noisy channel. The `cycle_k` columns hold the best fidelity kept
after `k` inference cycles; each cycle costs 56 pulse evaluations.

## Policy files

`policy.pt` is included for training seed 17 of each setting: 4 runs times 8
stages, 32 files and about 52 MB. These are the policies of Fig. 7 and of the
replay checks in `docs/reproduction.md`. For the other 20 runs only the stage
metadata, validation curves and test results are included. Their 160 policy
files are listed under `policies_not_in_repository` in `manifest.json` with
the path they belong at, their SHA-256 and their source file in the research
repository; the same hashes are in each run's `evaluation/summary.json`. No
figure or table needs a policy file.

## Which file feeds which figure

| Paper | Inputs |
| --- | --- |
| Fig. 2 | `runs/su4_segment/seed*/stages/*/validation_curve.csv` |
| Fig. 3, Table 1 (SU(4)) | `runs/su4_segment/seed*/evaluation/test_fidelity_by_cycle.csv` (cycle 10), `benchmarks/su4/*.csv` |
| Fig. 4, Table 1 (CNOT) | `runs/cnot_segment/seed*/evaluation/...`, `benchmarks/cnot/*.csv` |
| Fig. 5 | cycle 10 of `runs/su4_{segment,global,fidelity}/seed*/evaluation/...` |
| Fig. 6 | all cycles of `runs/{su4,cnot}_segment/seed*/evaluation/...` |
| Fig. 7 | `detuning/su4_segment_seed17/test_fidelity_by_bin.csv` |

The KAK reference column appears in both the RL and the benchmark files; it is
identical in all of them.

## Not included

- Per-episode training logs (`training_metrics.csv`, about 600 MB). No figure uses them.
- Task context arrays (`*.npz`) apart from the Fig. 7 test tasks, and raw
  inference arrays (`*.npy`). They were never committed to the research
  repository. `scripts/prepare_contexts.py` regenerates the contexts; with the
  reference files in `contexts/`, the test contexts equal the originals. The
  per-task fidelities are in `evaluation/`.
- GRAPE and CRAB optimized pulses. The research repository keeps only their
  per-task fidelities; the pulses are on the cluster and
  `scripts/run_benchmark.py` recomputes them. The code of the CRAB runs is in
  `archive/crab/`, outside `results/`.
- Training-resume checkpoints and replay buffers.

See [reproduction gaps](reproduction_gaps.md) for what these omissions mean.

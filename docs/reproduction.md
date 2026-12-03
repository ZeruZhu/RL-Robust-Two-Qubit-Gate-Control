# Reproduction

All commands run from the repository root after `pip install -e ".[train,plot,test]"`.
`requirements-tested.txt` lists the versions used for the release checks
(Linux x86-64, Python 3.13, CPU). The simulator is single-threaded NumPy; set
`OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` when running several processes,
otherwise thread oversubscription slows inference down by more than an order
of magnitude. `run_pipeline.py` sets them for its subprocesses.

Only load policy files you trust. Released policies (`policy.pt`) are loaded
with PyTorch's weights-only mode. Training-resume files also contain NumPy
replay buffers and random states and use full pickle loading.

## 1. Figures and numbers from the released results

```sh
python scripts/make_paper_figures.py [--formats pdf,svg,png] [--output figures/paper]
```

| Output | Paper |
| --- | --- |
| `fig2_training_curve` | Fig. 2, validation infidelity during training (segment projection, SU(4), six seeds) |
| `fig3_su4_infidelity` | Fig. 3, SU(4) infidelity histograms of RL, GRAPE, CRAB and the KAK reference |
| `fig4_cnot_infidelity` | Fig. 4, the same for CNOT |
| `fig5_observation_ablation` | Fig. 5, segment projection, global projection and fidelity-only |
| `fig6_inference_cycles` | Fig. 6, mean fidelity and mean gain per inference cycle |
| `fig7_detuning_robustness` | Fig. 7, fidelity distribution in each detuning bin |
| `data/table1_su4_statistics.csv`, `data/table1_cnot_statistics.csv` | Table 1 |
| `data/paper_numbers.json` | Every number quoted in the text that comes from these results |

The figure style (88 mm width, 8 pt, colors, histogram bins) is in
`configs/paper_figures.yaml`. The paper uses Helvetica Neue. Set
`PAPER_FONT_PATH` to a directory with its font files to match the lettering;
otherwise the script falls back to Nimbus Sans, Liberation Sans or DejaVu Sans
and says so. The numbers do not depend on the font.

Statistics pool all training seeds of a setting with equal weight:
histograms average the per-seed bin frequencies, and means and standard
deviations are taken over all seeds times 2,048 tasks.

## 2. Re-run the released policies

The released policies can be applied to the paper's test tasks and compared
task by task with the stored results. Policies are included for training seed
17 of each setting; the other runs' policy hashes are in `results/manifest.json`
([results layout](results.md#policy-files)), and the script stops with a
message when a run has no policy files.

```sh
# test tasks of one setting (2,048 tasks; a minute or two)
python scripts/prepare_contexts.py --config configs/su4_segment.yaml --split test \
    --reference-file results/contexts/su4_test_references.npz --output-dir work/contexts/su4_segment

# replay 32 evenly spaced tasks for ten cycles and compare
python scripts/check_released_policies.py --run results/runs/su4_segment/seed17 \
    --contexts work/contexts/su4_segment --tasks 32 --workers 4 --report work/replay_su4_segment_seed17.json
```

Use `configs/<setting>.yaml` matching the run; each setting needs its own test
contexts because the environment signature includes the observation type. For
`cnot_segment` use `--reference-file results/contexts/cnot_test_references.npz`.
`--tasks 0` replays all 2,048 tasks.

`--reference-file` pins the KAK reference pulses to the ones used in the paper.
Without it, the reference pulse computed on another machine can differ: on
Linux x86-64 about one SU(4) task in six is affected, on macOS arm64 every
SU(4) and every CNOT task; see
[reproduction gaps, G1](reproduction_gaps.md#g1-kak-reference-sign-depends-on-the-numerical-environment)
and [pinned reference pulses](#pinned-reference-pulses) below.

To produce full evaluation outputs instead of a comparison, use the evaluator
of the training pipeline on a stage root, for example
`python scripts/evaluate_cycle_shard.py --base-cache-dir work/contexts/su4_segment --stage-root results/runs/su4_segment/seed17/stages --output-dir work/eval --start-index 0 --stop-index 2048 --num-cycles 10 --workers 4`.

## 3. Train from scratch

```sh
python scripts/run_pipeline.py --config configs/su4_segment.yaml --run-dir outputs/su4_segment_seed17 \
    --seed 17 --cycles 10 --device cpu --reference-file results/contexts/su4_test_references.npz
```

The pipeline generates 20,000 training, 256 validation and 2,048 test contexts
(task seeds 800000+, 830000+, 920000+), trains the stages
`alpha_0, alpha_1, g_0, g_1, x_0, x_1, y_0, y_1` in order (20,000 episodes
each), and evaluates the frozen policies for ten cycles on the test tasks.
Alpha stages make 16 proposals per episode and the other stages four, so one
inference cycle costs 56 pulse evaluations and ten cycles cost
`1 + 56 * 10 = 561` evaluations per task including the reference pulse.
`--seed` sets the training seed only; task seeds come from the configuration.
`--device cuda` moves the networks to a GPU; the quantum simulation stays on the CPU.

For `cnot_segment` pass `--reference-file results/contexts/cnot_test_references.npz`;
its shared pulse pins the reference of the training and validation tasks too.

Retraining reproduces the results statistically, not bit for bit: the training
contexts of the random-SU(4) settings can differ from the paper's for the same
reason as the test tasks (G1), and GPU arithmetic differs from CPU arithmetic.
The six training seeds per setting in `results/` show the run-to-run spread.

Single stages can be run by hand:

```sh
python scripts/prepare_contexts.py --config configs/su4_segment.yaml --output-dir outputs/example/contexts/base \
    --reference-file results/contexts/su4_test_references.npz
python scripts/train_stage.py --config configs/su4_segment.yaml --active-stage alpha_0 \
    --input-cache-dir outputs/example/contexts/base --run-dir outputs/example/stages/alpha_0
```

Each later stage reads the previous stage's `materialized_cache`. A small check
of the whole workflow (tiny networks and data, a few minutes, no scientific
meaning):

```sh
python scripts/run_pipeline.py --config configs/su4_segment.yaml --run-dir outputs/smoke --cycles 2 --smoke
```

## 4. Detuning study (Fig. 7)

The paper's 16,000 detuning tasks (target, noise, KAK reference pulse and task
seed of each) are released unchanged in
`results/detuning/su4_segment_seed17/contexts/`. Replay the policies of
`su4_segment` seed 17, which the paper evaluates, on one task per bin:

```sh
python scripts/check_released_policies.py --run results/runs/su4_segment/seed17 \
    --contexts results/detuning/su4_segment_seed17/contexts \
    --expected results/detuning/su4_segment_seed17/test_fidelity_by_bin.csv \
    --use-cached-noise --tasks 40 --workers 4
```

`--use-cached-noise` is required: the detunings are the stored values, not a
fresh Gaussian draw. The stored result,
`results/detuning/su4_segment_seed17/test_fidelity_by_bin.csv`, holds the
fidelity after ten cycles. The check compares every task with a tolerance of
1e-5 and exits with a nonzero status if any task exceeds it, which usually
happens for a few tasks: an almost tied accept/reject decision can go the other
way on another machine, and the two trajectories then separate (gaps G5). On
Linux x86-64, 38 of these 40 tasks matched to 1e-5 (largest difference
8.3e-5); on another machine 37 matched, and task 950256 differed by 4.8e-3. The
number of workers does not change the result.

To evaluate all 16,000 tasks, as for Fig. 7:

```sh
python scripts/evaluate_cycle_shard.py --base-cache-dir results/detuning/su4_segment_seed17/contexts \
    --stage-root results/runs/su4_segment/seed17/stages --output-dir work/detuning_eval \
    --start-index 0 --stop-index 16000 --num-cycles 10 --use-cached-noise --workers 4
```

To generate the tasks anew, for example with other bins, use
`scripts/prepare_detuning_contexts.py` and pass its output directory as
`--base-cache-dir`:

```sh
python scripts/prepare_detuning_contexts.py --config configs/su4_segment.yaml \
    --reference-cache work/contexts/su4_segment --output-dir work/contexts/detuning
```

The generator draws 40 detuning-magnitude bins of width 0.1 sigma (0 to 4 sigma,
sigma = 5e6 rad/s) with 400 Haar-random tasks each (task seeds 940000-955999),
both qubit detunings in the same bin with random signs. It recomputes the KAK
reference pulses, which can differ from the paper's on another machine (G1).

## 5. GRAPE and CRAB

```sh
python scripts/run_benchmark.py --env-config configs/su4_segment.yaml \
    --contexts work/contexts/su4_segment/test.npz --method grape --output-dir work/grape --limit 2048
python scripts/run_benchmark.py --env-config configs/su4_segment.yaml \
    --contexts work/contexts/su4_segment/test.npz --method crab --output-dir work/crab --limit 2048
```

Both start from the KAK reference pulse of each task and maximize the fidelity
averaged over the Gaussian detuning distribution (seven-node quadrature),
for at most 300 updates. GRAPE uses 140 piecewise-constant time bins and projected
Adam with a backtracking line search; CRAB uses two random Fourier frequencies
per control (`n_f = 2`, drawn per task) and L-BFGS-B with a continuous adjoint
gradient. The settings are in `configs/benchmarks.yaml`. The held-out detuning
of each task is used only for the final evaluation. GRAPE reuses one optimized
pulse for identical target and reference pulses (all CNOT tasks). `--smoke`
runs one update on one quadrature node for testing. The stored per-task
results are in `results/benchmarks/<target>/{grape,crab}.csv`.

The research code that produced the stored CRAB numbers, including the frozen
Fourier and dynamics module `crab.py` that both the SU(4) and the CNOT run
imported, is kept verbatim in [`archive/crab/`](../archive/crab/README.md).
The released `walsh_rl.benchmarks.fourier` gives bit-identical results to it.

## 6. Research-code parity

With a checkout or archive of the research repository
(branch `paper-experiments-20261014`, commit `5e587d3`):

```sh
python tools/compare_upstream.py --upstream /path/to/RL_Quantum_Gate_Control --output work/upstream_parity.json
```

It runs the released and the original simulator and calibration environments
side by side on the same tasks and random actions for all four settings.

## 7. Pinned reference pulses

| File | Tasks | Source |
| --- | --- | --- |
| `results/contexts/su4_test_references.npz` | 2,048 SU(4) test tasks, one pulse each | original test contexts of the `su4_segment` seed-17 run |
| `results/contexts/cnot_test_references.npz` | every CNOT task, one shared pulse | original test contexts of the `cnot_segment` seed-17 run |
| `results/detuning/su4_segment_seed17/contexts/test.npz` | the 16,000 Fig. 7 tasks | the original file itself |

Users only pass a reference file to `--reference-file` (`prepare_contexts.py`,
`run_pipeline.py`). Context generation recomputes the KAK fidelity of every
listed task and stops with an error if one differs from the stored value. The
CNOT file also holds the shared pulse as `common_coefficients`, which pins the
CNOT training and validation tasks as well.

The reference files are made in two steps:

1. The maintainer copies the pulses from the original test contexts of a run
   (`contexts/base/test.npz`, kept on the cluster and never committed to the
   research repository) and checks them against the stored results, without
   simulation:

   ```sh
   python tools/extract_test_references.py --shared \
       --original <research run>/contexts/base/test.npz \
       --stored results/runs/cnot_segment/seed17/evaluation/test_fidelity_by_cycle.csv \
       --output results/contexts/cnot_test_references.npz \
       --research-path RL_results/<run>/contexts/base/test.npz
   ```

   The tool requires the task seeds to equal the stored ones and the KAK
   fidelity of every task to equal the stored `kak_reference`; with `--shared`
   (CNOT) it also requires one target and one pulse for all tasks. It records
   the SHA-256 of the original file in the JSON file next to the output and in
   `results/manifest.json`. For SU(4), leave out `--shared` and use a
   `su4_segment` run. The SHA-256 of the originals are `39c4455e...` (SU(4); the
   same file for the segment and global projection runs) and `a38c11a1...`
   (CNOT, the same for all CNOT runs).
2. Users load the file with `--reference-file`, as in sections 2 and 3.

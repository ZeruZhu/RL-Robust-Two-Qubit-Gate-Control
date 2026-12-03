# CRAB source as run for the paper

Verbatim copies of the research code that produced the CRAB results in
`results/benchmarks/{su4,cnot}/crab.csv`. They are kept for provenance and are
not imported by the released package; use `scripts/run_benchmark.py --method crab`
to run CRAB. Code here is under the repository's MIT License.

## How the original runs were put together

The two paper runs (`20261014_robust_K2_lbfgs300_su4_20261014` and
`..._cnot_20261014` in the research repository) ran the L-BFGS-B driver
`lbfgs/crab_lbfgs.py`. The driver does not import `crab.py` from the research
checkout but from a frozen snapshot, the directory
`GRAPE/outputs/crab/20261007_222317_continuous_robust_K2_K4_n1600` on the
cluster, given as `reference_root` in both run configurations, and refuses to
run if `crab` comes from anywhere else. `crab.py` holds the Fourier pulse
parameterization (`FourierPulse`) and the continuous Lindblad propagation
(`ContinuousDynamics`). It imports `exchange_grape.py` from the directory above
it, and that imports the `walsh_rl` package copied into the snapshot.

| Here | Origin | Checked against |
| --- | --- | --- |
| `reference_root/source/` (33 files) | `<snapshot>/source/`, copied unchanged from the cluster on 2026-12-03 | `source_hashes` in `reference_root/provenance.json`, the snapshot's own record; `crab.py` (`91ebdb54...`), `run_crab_slurm.sh` and `exchange_grape.py` also against `RL_results/paper_results_20261014/manifest.json` in the research repository |
| `reference_root/{provenance,validation,manifest,cost_calibration}.json` | the same files in `<snapshot>/` | written by the research code when the snapshot was frozen on 2026-10-07; not in the research repository |
| `lbfgs/*` | `<run>/source/` of both paper runs | `<run>/provenance.json`, `source_sha256` |

`provenance.json` holds the source hashes and `validation.json` the checks
run on the snapshot. `manifest.json` and `cost_calibration.json` belong to the
snapshot's own Nelder-Mead jobs (K=2 and K=4 on 1,600 SU(4) targets), run
before the paper's L-BFGS-B runs; their configurations and results stay on the
cluster.

`SHA256SUMS` lists every file here except this README. All 33 snapshot files
match the hashes in the snapshot's `provenance.json`. Their content is in the git history of the
research repository: 31 are byte-identical to the files at `5e587d3`, and two,
`walsh_rl/envs/fidelity_only_multi_agent_env.py` and
`walsh_rl/training/fidelity_only_multi_agent.py`, are older versions of those
files. Neither is imported on the CRAB path: `crab.py` imports
`exchange_grape.py`, which imports only `walsh_rl.quantum_ops`,
`walsh_rl.controls`, `walsh_rl.fidelity_only_controls` and `walsh_rl.noise`.
`provenance.json` names the GRAPE run the snapshot's physics code was copied
from and the research commit it was taken at (`c5ce1d1`).

The Slurm scripts and the four JSON files keep the cluster paths of the original
runs (`/gpfs/scratch/...`) as they were; they record how the runs were made
and do not work outside the cluster.

Run with the `walsh_rl` of `5e587d3`, the archived `crab.py` gives
bit-identical pulses, objectives and channels to the released
`walsh_rl.benchmarks.fourier`
([validation](../../docs/validation.md#crab-source-snapshot)).

# Reproduction gaps

Recorded on 2026-12-01 while assembling this release from the research branch
`paper-experiments-20261014` (commit `5e587d3`). Each item says what could not
be reproduced exactly or is missing, how much it matters, and what would close
it. No data were invented to fill a gap.

## G1. KAK reference sign depends on the numerical environment

**What.** `canonical_decomposition` (in `walsh_rl/baselines/two_qubit_kak.py`)
determines each of the four single-qubit SU(2) factors only up to its sign.
U and -U give the same gate, but they compile to different constant pulses, so
the reference pulse and its noisy fidelity change. Which sign comes out depends
on floating-point details of the eigensolver. On the machine used for this
release (Linux x86-64, NumPy 2.5.3, SciPy 1.18.1), 321 of the 2,048 random-SU(4)
test tasks (15.7%) get a different reference pulse than in the paper, and their
KAK fidelity differs by up to 0.14. Targets and noise samples are identical for
all tasks. For CNOT the default pulse there differs from the paper's in one
phase coefficient (coefficient 25, by 0.24) but gives the same channel
(largest difference 2e-15) and KAK fidelity on all 2,048 tasks.

On macOS arm64 (macOS 15.7, checked 2026-12-02 with the pinned NumPy and SciPy
wheels, which use Apple Accelerate, and with conda-forge NumPy 2.5.5 on
OpenBLAS) it is worse: besides the factor signs,
the two fixed local segments between the exchange pulses (coefficients 7-12 and
14-19, the same for every task) compile to different constant controls for the
same gates (another branch of the global phase and matrix logarithm in
`constant_hamiltonian_for_unitary`). Every SU(4) task and every CNOT task then gets a different reference
pulse; for CNOT the KAK fidelity differs by up to 0.28.

**Effect.** Without a fix, regenerating the test tasks on another machine
changes the starting point of the RL calibration, of GRAPE and of CRAB on the
affected tasks.

**What was done.** The original test contexts of the paper's runs
(`contexts/base/test.npz`), which were never committed to the research
repository, were copied from the cluster on 2026-12-03. Their SHA-256 equal
those recorded in the research repository (`39c4455e...` for the SU(4) segment
and global projection runs, `a38c11a1...` for all CNOT runs).
`tools/extract_test_references.py` copies their reference pulses to
`results/contexts/su4_test_references.npz` and
`results/contexts/cnot_test_references.npz`; the KAK fidelities in the originals
equal the stored ones exactly on all 2,048 tasks of each. All CNOT tasks share
one pulse, so the CNOT file pins training and validation tasks too.
`scripts/prepare_contexts.py --reference-file` (also `run_pipeline.py`) uses the
files. Test contexts generated with them equal the original files in every array
(largest difference 6e-15), and the released policies reproduce the stored
per-task results ([validation](validation.md)).

Until 2026-12-03 this repository shipped a reconstruction of the SU(4) file,
found by trying the 16 sign patterns of the four factors on each task. It
agrees with the original pulses to 5e-11 (relative), so the replays made with
it remain valid.

**Still open.**
- The fidelity-only runs used their own test context file (`4140614a...` in the
  research repository), which was not retrieved. Its stored KAK fidelities
  equal those of the other SU(4) runs on all 2,048 tasks, and replay with the
  SU(4) file reproduces those runs ([validation](validation.md)).
- The SU(4) training and validation contexts have no stored per-task KAK
  fidelity, and their original files stay on the cluster. Retraining on another
  machine therefore uses statistically equivalent but not identical training
  tasks.
- A sign convention fixed in the code (for example, choosing each factor's sign
  by a deterministic rule) would remove the problem for future runs, but it
  would change the reference pulses relative to the paper, so it is not applied here.

## G2. Detuning study (Fig. 7) contexts

Closed on 2026-12-03. The original test contexts of the detuning study
(`contexts/binned_detuning_40x400_seed940000_20261014/test.npz` of the
`su4_segment` seed-17 run; SHA-256 `c1bbc04c...`, as recorded in the research
repository) were copied from the cluster and are released unchanged in
`results/detuning/su4_segment_seed17/contexts/`. They hold the target, noise,
reference pulse and task seed of all 16,000 tasks; seeds and detuning bins equal
the stored results. Replaying the released policies on 40 of them, one per
bin, matches the stored fidelity after ten cycles to 1e-5 on 38 tasks; the
other two differ by up to 8.3e-5 through floating-point divergence (G5)
([validation](validation.md#released-policies-against-the-stored-per-task-results)).

Contexts regenerated with `scripts/prepare_detuning_contexts.py` still
recompute the reference pulses and can differ from the paper's (G1). Before the
originals were available, 12 of 40 sampled tasks, one per bin, did not match
after regeneration, 11 of them because of the reference sign.

## G3. Fig. 7 uses one training seed

The detuning study evaluates only the `su4_segment` policies of training seed 17.
All other figures pool six seeds. No detuning evaluations exist for the other seeds.

## G4. Two runs were evaluated on a GPU

The ten-cycle test evaluation of `su4_segment` seeds 29 and 43 ran on a GPU.
Their cycle-one fidelities differ from the CPU-computed training caches by up to
2.3e-6 and 1.1e-4 on a few tasks (audited in the research repository). A CPU
replay of 16 tasks per run agrees with the stored values to 4e-6 and 2e-8.

## G5. Small replay differences from floating-point arithmetic

Replaying the released policies on a different machine gives per-task
fidelities equal to the stored ones within about 1e-6 for almost all tasks. On
rare tasks, a proposal whose fidelity is almost tied with the current one is
accepted in one environment and rejected in the other, and the two trajectories
separate. This happened for one of 384 sampled tasks (7e-4 after ten cycles),
for 8 of the 2,048 tasks of `su4_segment` seed 17 (at most 6.3e-3), for 2 of
40 sampled detuning tasks (at most 8.3e-5) and, on macOS arm64, for 1 of 16
sampled SU(4) tasks (1.6e-5). On another machine, 3 of the 40 detuning tasks
separated, task 950256 by 4.8e-3. Which tasks separate, and by how much,
depends on the machine, so a strict per-task check
(`scripts/check_released_policies.py`) can exit with a nonzero status. The mean
fidelity after each cycle still agrees with the stored mean to 4e-6.

## G6. Material not in the research repository

- Policies of the 20 runs with training seeds other than 17: in the research
  repository, not here (see G9). Their hashes are in `results/manifest.json`.
- Original task context arrays (`*.npz`): never committed. The Fig. 7 test
  contexts are released (G2), and so are the reference pulses of the SU(4) and
  CNOT test tasks, the only part of those contexts that is not regenerated
  identically (G1). The other context files and the raw inference arrays
  (`*.npy`) of all runs stay on the cluster.
- GRAPE and CRAB optimized pulses: only per-task fidelities were committed. The
  pulses of the paper's runs are on the cluster (about 40 MB) but not released.
  `scripts/run_benchmark.py` recomputes them, which takes many CPU hours for
  2,048 tasks.
- Per-episode training logs (`training_metrics.csv`, about 600 MB) are in the
  research repository but not released; no figure uses them.
- Runtime and hardware of the original runs were not recorded.

## G7. CRAB source snapshot

Closed on 2026-12-03. The original CRAB launcher loaded a frozen copy of the
Fourier and dynamics code (`crab.py`) from a snapshot directory on the cluster,
the same for the SU(4) and the CNOT run. The snapshot was copied from the
cluster; all 33 source files match the hashes recorded in its own
`provenance.json`, 31 equal the research files at `5e587d3`, and the other two
are older versions of modules that the CRAB code does not import. The released
`walsh_rl.benchmarks` reproduces values computed with the original code
exactly, which `tests/test_benchmarks.py` checks against stored values
([provenance](provenance.md#crab-source)). Release `v1.0.0` holds a verbatim
copy under `archive/crab/`; later versions keep only the hashes. The CRAB
numbers in `results/` are the stored research results, not a re-run.

## G8. Fonts

The paper's Figs. 2-7 use Helvetica Neue, which cannot be redistributed. The
figure script uses it when `PAPER_FONT_PATH` points to its files and otherwise
falls back to another sans-serif font. Rendered figures are therefore not
tracked; their data in `figures/paper/data/` are.

## G9. Decisions for the authors

- **Citation.** The code is under the MIT License and the data and figures
  under CC BY 4.0 (`LICENSE`, `LICENSE-DATA`), and `CITATION.cff` describes the
  repository. The paper's reference (arXiv identifier) and a DOI for an
  archived release (for example Zenodo) still have to be added; the paper's
  Code availability and Data availability statements should cite that release.
- **Policy storage.** Only the 32 policy files of training seed 17 are in this
  repository (about 52 MB). The other 160 (about 260 MB) stay in the research
  repository at `5e587d3`, listed with their SHA-256 in `results/manifest.json`.
  If the research repository is not made public, they should go to an archive
  such as Zenodo with a DOI, so that every run can be replayed.

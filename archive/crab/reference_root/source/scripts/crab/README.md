# Continuous Fourier CRAB + Nelder-Mead

This protocol supersedes the sampled-140-bin and evaluation-capped proposal
in `GRAPE/CRAB_BENCHMARK_PLAN.md`. The executed settings are in each job's
`config.yaml`, `cost_calibration.json`, and `manifest.json`.

## Task and information

Two CPU jobs, K=2 and K=4, each optimize the same 1,600 cached Haar-random
SU(4) targets with identity initial operator. Their held-out detuning pairs
are the exact pairs in the completed September 22 GRAPE follow-up (seeds
920000--921599). Independent qubit detunings have standard deviation 5e6
and are constant throughout the 210 ns gate. The reference's relaxation,
dephasing, Pauli convention, and seven-segment SQ/TQ Hamiltonian are unchanged.
The reference `walsh_rl` physics and `exchange_grape.py` are snapshotted.

Each target is optimized from its cached KAK pulse. Robust optimization uses
the same 7-by-7 Gauss-Hermite ensemble, not the actual test detuning. Held-out
fidelity never selects an update or final pulse. Basis seed 17 is combined
with the context seed and control-channel index; K=2 frequencies are nested
in K=4. These are two single-basis-seed benchmarks, not best-of-three searches.

## Continuous waveform

For each of the 27 segment-specific Cartesian control channels and normalized
time tau in its own 30 ns segment, the dimensionless correction is

$$
h_j(\tau)=c_j+\sum_{k=1}^{K}
\left[a_{jk}\sin(\omega_{jk}\tau)+b_{jk}\cos(\omega_{jk}\tau)\right],
\quad \omega_{jk}=2\pi k(1+r_{jk}),\quad r_{jk}\sim U[-0.5,0.5].
$$

Physical controls are the KAK Cartesian control plus the corresponding
physical scale times this correction. Scales are alpha=4e7, exchange=1.6e7,
and X/Y=8e6. Frequencies remain fixed. There are 27(1+2K) parameters: 135 and
243 respectively. No per-time-point amplitude is independently optimized.
No endpoint envelope is introduced. Controls are continuous within each
segment, including at its midpoint; the original segment switches remain.

The Schrodinger-picture superoperator is propagated as a real 16-by-16 Pauli
transfer matrix, an orthonormal change of representation of exactly the same
Lindblad equation. SciPy DOP853 integrates each continuous segment, with
rtol=1e-8, atol=1e-10, and an additional maximum step of one eighth of the
shortest Fourier period. The 49 ensemble channels share a vectorized solve.
Integration steps are numerical accuracy controls, not physical pulse bins.
Final held-out replay uses rtol=1e-11, atol=1e-13, and twice the temporal
resolution; disagreement above 2e-7 fails the sample. Stored 401-point pulse
samples per segment are for visualization only, not the propagated waveform.

## Continuous amplitude certificate

The discrete GRAPE feasible set constrains the sum/difference coefficients
of pairs of times separated by half a segment. For the continuous extension,
apply these same constraints to every pair (tau, tau+1/2), tau in [0,1/2].
With R_jk=sqrt(a_jk^2+b_jk^2), conservative analytic envelopes are

$$
E_{0j}=\sum_k R_{jk}|\cos(\omega_{jk}/4)|,
\qquad E_{1j}=\sum_k R_{jk}|\sin(\omega_{jk}/4)|.
$$

Divide all coefficients of a channel by
max(1, |c_j|+E_0j, E_1j). Its even and odd residual pair coefficients then
remain in [-1,1] for every time, not merely on an inspection grid.

For each transverse X/Y pair, a further common factor lambda in [0,1] is
applied to their entire Fourier coefficient vectors. Let b be the baseline
transverse vector, d the physical DC residual vector, and e0/e1 the physical
componentwise oscillation envelopes. Require

$$
\left\|\,|b+\lambda d|+\lambda e_0\,\right\|_2
\leq\Gamma_{\mathrm{lim},0},
\qquad \lambda\|e_1\|_2\leq\Gamma_{\mathrm{lim},1}.
$$

The reference radial limits are max(pi/(2*30ns), |KAK gamma|) for each
coefficient mode. The initial mode-one KAK coefficients are zero. A bisection
finds the largest certified lambda along each ray. This global scaling
preserves the continuous Fourier form; there is no pointwise clipping,
midpoint discontinuity, or sampled waveform substitution.

These certificates are sufficient, not necessary: they can exclude waveforms
whose Fourier terms cancel. The CRAB family is consequently a conservative
subset of the corresponding continuous constraint set. This restriction,
as well as basis truncation, must be disclosed when interpreting a fidelity
gap. The method does not silently grant CRAB a larger amplitude envelope.

## Initialization and fixed iteration count

Use SciPy 1.12 adaptive Nelder-Mead, not a new hand-written optimizer. All
Fourier corrections start at zero (the exact KAK pulse). The explicit simplex
contains this vertex and 0.05 coordinate perturbations around a small inward
transverse-DC anchor, which avoids collapsing oscillatory vertices at a KAK
radial boundary. The frequencies and physical scales are not optimized.

Iteration zero records KAK. Initialization requires D+1 objective scores,
counted as such. Then execute exactly I complete simplex updates. SciPy's
nit includes initialization, so maxiter=I+1 and a callback counter verifies
I actual updates. Negative xatol/fatol deliberately disable early convergence
in this fixed-budget experiment; the expected SciPy status is its iteration
limit, not a claim of convergence. No maxfev limit truncates the requested
updates. No random restart or basis redraw is performed.

For each K independently,

$$
I_K=\max\left(300,\operatorname{median}_{\rm pilot}
\left\lceil\frac{\widehat C_{\rm GRAPE}-C_{\rm simplex,K}}
{C_{\rm update,K}}\right\rceil\right)
$$

with upward integer rounding after the median. The pilot uses validation
seeds 830000 and 830001, not any of the test cases, and 24 CRAB updates.
On the same CPU and one BLAS thread, measure GRAPE forward-only and
forward-plus-gradient objective calls (including the mapping pullback),
then estimate its cost using the actual reference counts: 300 gradient calls
and 604.298125 total objective calls on average. Thus

$$
\widehat C_{\rm GRAPE}=300 C_{\rm gradient+forward}
+304.298125 C_{\rm forward}.
$$

CRAB initialization and mean subsequent update CPU times are measured
separately. No held-out evaluation or file callback is used in this timing
pilot. This is an estimate, not a guarantee of equal realized costs: search
branches and integration effort can change later. All realized calls and
times are logged. The 300-update minimum can exceed the estimated GRAPE
budget, as explicitly requested.

## Results and uncertainty

- `samples/seed*/iteration_fidelity.csv`: initial KAK plus every completed
  simplex update. `average_gate_fidelity` is the complete gate on the actual
  held-out detuning. `objective_average_gate_fidelity` is the 49-node weighted
  optimizer mean. `objective_noise_std` is its within-ensemble deviation.
- `objective_calls.csv`: every actual ensemble objective evaluation,
  including simplex construction and rejected candidates. Reuse of the
  already evaluated KAK vertex does not repeat a physical propagation.
- `iteration_summary.csv`: mean, population std, and SEM across completed
  test contexts at every update, including the contributing sample count.
- `eval_results.csv` / `eval_summary.json`: final per-context and aggregate
  metrics, paired RL comparisons, completion and failure counts.
- `final_pulse.npz`: raw optimizer parameters, certified Fourier coefficients,
  actual frequencies, KAK initializer, target, evaluator noise, dense samples
  for plotting, and independently replayed final superoperator.

The incumbent is selected only by robust objective. Held-out evaluation is
cached if the incumbent waveform is unchanged. Optimizer timing excludes
held-out diagnostics; production timing may include small trace-writing
overhead. Objective-call timing isolates objective evaluation itself.
The strict final replay is an additional diagnostic, not a selection step.

The fidelity metric is F_avg=(4 F_pro+1)/5 with
F_pro=Re Tr(U_super^dagger E)/16, identical to the existing GRAPE/RL metric.
Std across 1,600 target/noise cases is not std across optimizer seeds or
measurement uncertainty. Actual measurement shots are not modeled.

## Execution

`calibrate.py` writes a partial and then completed cost calibration JSON.
`submit_crab.py --calibration ... --submit` snapshots the frozen reference
physics and CRAB code, then submits exactly two main jobs. All outputs and
Slurm stdout/stderr live under `GRAPE/outputs/crab/<timestamp>.../`.
Each job uses 32 CPU workers, 16 GiB, one BLAS thread per worker, and a
48-hour limit on `long-40core-shared`, with the existing scratch conda env.
Completed samples can be resumed only with the same config fingerprint;
interrupted samples restart from KAK. No unrelated jobs are modified.

Tests: `python -m unittest -v test_crab` from this scripts directory.

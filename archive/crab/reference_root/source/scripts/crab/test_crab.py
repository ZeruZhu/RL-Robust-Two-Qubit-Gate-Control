"""Continuous physics, global bounds, update counting, and feedback isolation."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import yaml

from crab import (ContinuousDynamics, FourierPulse, Dynamics, PulseMap, PTM_BASIS,
                  aggregate, optimize, read_contexts, run_sample)

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "RL_results").is_dir())
REFERENCE = PROJECT / "GRAPE/outputs/20260922_033510_followup_exchange210ns_robust_bins140_1600_iter300"


class CrabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((REFERENCE / "configs/robust_bins140.yaml").read_text())["env_config"]
        cls.context = read_contexts(REFERENCE / "paired_contexts_1600.npz", 1)[0]

    def pulse(self, k=2):
        return FourierPulse(self.context["analytic_coefficients"], self.config, k, 17, self.context["seed"])

    def settings(self, **overrides):
        return dict(method="robust", iterations=2, basis_size=1, basis_seed=17,
                    eval_episodes=1, detuning_std=5e6, robust_quadrature_order=1,
                    rtol=1e-8, atol=1e-10, points_per_period=8, **overrides)

    def test_nested_frequencies_and_simplex(self):
        small, large = self.pulse(2), self.pulse(4)
        np.testing.assert_array_equal(small.omega, large.omega[:, :2])
        self.assertEqual(small.dimension, 135)
        self.assertEqual(large.dimension, 243)
        for pulse in (small, large):
            simplex = pulse.initial_simplex()
            np.testing.assert_array_equal(simplex[0], np.zeros(pulse.dimension))
            self.assertEqual(np.linalg.matrix_rank(simplex[1:]), pulse.dimension)

    def test_global_bounds_and_continuity(self):
        pulse = self.pulse(4)
        times = np.linspace(0, 0.5, 1001)
        for scale in (0.05, 1, 100):
            raw = scale*np.random.default_rng(51).normal(size=pulse.shape)
            coefficients = pulse.project(raw)
            left = pulse.channel_values(coefficients, times)
            right = pulse.channel_values(coefficients, times+0.5)
            even, odd = (left+right)/2, (left-right)/2
            self.assertLessEqual(np.max(np.abs((even-pulse.base)/pulse.scales)), 1+1e-12)
            self.assertLessEqual(np.max(np.abs(odd/pulse.scales)), 1+1e-12)
            for mode, values in enumerate((even, odd)):
                magnitudes = np.hypot(values[:, 11:19], values[:, 19:27])
                self.assertTrue(np.all(magnitudes <= pulse.reference.gamma_limits[mode]+1e-7))
            for segment in range(7):
                near = pulse.physical(coefficients, segment, np.array([0.5-1e-10, 0.5+1e-10]))
                self.assertLess(np.max(np.abs(near[1]-near[0])), 10)
                if segment % 2:
                    np.testing.assert_array_equal(near[:, :6], 0)
                else:
                    np.testing.assert_array_equal(near[:, 6], 0)

    def test_continuous_kak_replay(self):
        pulse = self.pulse()
        dynamics = ContinuousDynamics(self.config, self.context["target"], pulse, self.settings())
        coefficients = pulse.project(np.zeros(pulse.dimension))
        ptm = dynamics.channels(coefficients, self.context["noise"][None, :2])[0]
        channel = PTM_BASIS @ ptm @ PTM_BASIS.conj().T
        mapping = PulseMap(self.context["analytic_coefficients"], self.config, 140)
        reference = Dynamics(self.config, self.context["target"], 140)
        _, _, prefixes = reference.channel(mapping.physical(np.zeros(mapping.shape)), self.context["noise"][:2])
        np.testing.assert_allclose(channel, prefixes[-1], atol=1e-8)
        self.assertAlmostEqual(reference.score(channel), self.context["analytic_agf"], delta=1e-8)

    def test_nonconstant_integration_convergence(self):
        pulse = self.pulse(4)
        raw = np.random.default_rng(20).normal(0, 0.15, pulse.shape)
        raw[11:, 0] = -0.1*pulse.base[11:]/pulse.scales[11:]
        coefficients = pulse.project(raw)
        settings = self.settings()
        regular = ContinuousDynamics(self.config, self.context["target"], pulse, settings)
        tighter = ContinuousDynamics(self.config, self.context["target"], pulse,
                                     dict(settings, rtol=1e-11, atol=1e-13, points_per_period=16))
        nodes = np.array([self.context["noise"][:2], [3e7, -3e7]])
        a = regular.channels(coefficients, nodes)
        b = tighter.channels(coefficients, nodes)
        np.testing.assert_allclose(a, b, atol=2e-8)
        self.assertGreater(np.ptp(pulse.channel_values(coefficients, np.linspace(0, 1, 100))[:, 0]), 1e5)
        independent = Dynamics(self.config, self.context["target"], 5600)
        midpoints = (np.arange(800)+0.5)/800
        samples = np.concatenate([pulse.physical(coefficients, s, midpoints) for s in range(7)])
        _, _, prefixes = independent.channel(samples, nodes[0])
        continuous_channel = PTM_BASIS @ b[0] @ PTM_BASIS.conj().T
        self.assertAlmostEqual(independent.score(prefixes[-1]), independent.score(continuous_channel), delta=2e-6)

    def test_vectorized_noise_matches_independent_solves(self):
        pulse = self.pulse(2)
        coefficients = pulse.project(np.random.default_rng(6).normal(0, 0.03, pulse.shape))
        dynamics = ContinuousDynamics(self.config, self.context["target"], pulse, self.settings())
        nodes = np.array([[0, 0], [4e6, -8e6], [2e7, -2e7]])
        together = dynamics.channels(coefficients, nodes)
        apart = np.array([dynamics.channels(coefficients, node[None])[0] for node in nodes])
        np.testing.assert_allclose(together, apart, atol=2e-8)

    def test_fixed_updates_and_hidden_noise_isolation(self):
        class CheapDynamics:
            rhs_calls = 0

            def objective(self, coefficients, detunings, weights):
                values = (0.95-0.002*np.sum((coefficients-0.01)**2)
                          + 0.01*detunings[:, 0]/5e6)
                self.rhs_calls += 1
                mean = float(weights @ values)
                return mean, float(np.sqrt(weights @ (values-mean)**2))

        pulse = self.pulse(1)
        settings = dict(self.settings(), iterations=5, robust_quadrature_order=3)
        outputs = [optimize(pulse, CheapDynamics(), settings, noise) for noise in ([0, 0], [5e6, -1e7])]
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        for _, _, rows, diagnostics in outputs:
            self.assertEqual([r["iteration"] for r in rows], list(range(6)))
            self.assertEqual(diagnostics["completed_updates"], 5)
            self.assertEqual(diagnostics["initialization_objective_evaluations"], pulse.dimension+1)
            self.assertEqual(rows[-1]["objective_evaluations"], diagnostics["scipy_function_calls"])
            self.assertTrue(np.all(np.diff([r["objective_average_gate_fidelity"] for r in rows]) >= 0))
        self.assertNotEqual(outputs[0][2][-1]["average_gate_fidelity"], outputs[1][2][-1]["average_gate_fidelity"])

    def test_real_result_resume_and_aggregation(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(output_dir=temp, env_config=self.config, crab=self.settings())
            result = run_sample((0, self.context, config, "test"))
            self.assertEqual(result, run_sample((0, self.context, config, "test")))
            with self.assertRaises(ValueError):
                run_sample((0, self.context, config, "changed"))
            aggregate(config, [result], [])
            summary = json.loads((Path(temp)/"eval_summary.json").read_text())
            self.assertTrue(summary["all_successful"])
            self.assertEqual(summary["average_gate_fidelity_std"], 0)
            with (Path(temp)/"iteration_summary.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(float(rows[-1]["average_gate_fidelity_mean"]), result["average_gate_fidelity"])

    def test_frozen_snapshot_and_slurm_spool(self):
        scripts = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = root/"source/scripts/crab"
            frozen.mkdir(parents=True)
            shutil.copytree(REFERENCE/"source/walsh_rl", root/"source/walsh_rl")
            shutil.copy2(REFERENCE/"source/scripts/exchange_grape.py", root/"source/scripts/exchange_grape.py")
            shutil.copy2(scripts/"crab.py", frozen/"crab.py")
            spool = root/"slurm_script"
            shutil.copy2(scripts/"run_crab_slurm.sh", spool)
            contexts = root/"contexts.npz"
            c = self.context
            np.savez(contexts, seeds=[c["seed"]], targets=[c["target"]], noise=[c["noise"]],
                     analytic_coefficients=[c["analytic_coefficients"]], analytic_agfs=[c["analytic_agf"]],
                     rl_agfs=[c["rl_agf"]])
            config = dict(output_dir=str(root/"output"), context_file=str(contexts), workers=1,
                          env_config=self.config, crab=dict(self.settings(), iterations=1))
            path = root/"config.yaml"
            path.write_text(yaml.safe_dump(config))
            result = subprocess.run(["bash", str(spool), str(path), str(frozen)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            summary = json.loads((root/"output/eval_summary.json").read_text())
            self.assertTrue(summary["all_successful"])
            self.assertEqual(summary["iteration_count"], 1)


if __name__ == "__main__":
    unittest.main()

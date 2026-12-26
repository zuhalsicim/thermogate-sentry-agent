"""
Unit & Integration Tests for ThermoGate Sentry 3.1.0 Agent Tracing Submission.
"""

from __future__ import annotations

import unittest
import sentry_sdk
from physics_cooling import (
    CoolingTask,
    HeatsinkDesign,
    check_physics_invariants,
    generate_benchmark_tasks,
    predict_naive_kelvin_int8_surrogate,
    solve_exact_fvm,
)
from stats_gate import exact_two_sided_sign_test_p, summarize_paired_runs
from thermogate_agent import init_sentry_tracing, run_thermal_agent


class TestThermoGateSentry(unittest.TestCase):
    def test_exact_fvm_energy_conservation(self) -> None:
        task = CoolingTask("THERM-TEST", 185.0, 298.15, 353.15, 240.0, 0.78)
        design = HeatsinkDesign(fin_count=24, channel_width_mm=1.8, inlet_velocity_mps=2.5)
        res = solve_exact_fvm(task, design)
        self.assertLess(res.conservation_residual_pct, 1e-4)
        self.assertGreater(res.t_max_kelvin, task.ambient_kelvin)

    def test_naive_int8_violates_invariants_caught_by_gate(self) -> None:
        task = CoolingTask("THERM-POISON", 215.0, 300.15, 355.15, 250.0, 0.88)
        design = HeatsinkDesign(fin_count=16, channel_width_mm=2.2, inlet_velocity_mps=1.75)
        naive = predict_naive_kelvin_int8_surrogate(task, design)
        exact = solve_exact_fvm(task, design)
        self.assertLess(naive.t_max_kelvin, exact.t_max_kelvin - 4.0)
        verdict = check_physics_invariants(task, naive)
        self.assertFalse(verdict.passed)

    def test_sentry_v3_streamed_spans_and_zero_unsafe_escapes_in_v02(self) -> None:
        tasks = generate_benchmark_tasks(n_tasks=12)
        cap_v1 = init_sentry_tracing(dsn=None, release="test-v0.1")
        b_runs = [run_thermal_agent(t, mode="buggy_v0_1") for t in tasks]
        sentry_sdk.flush()

        cap_v2 = init_sentry_tracing(dsn=None, release="test-v0.2")
        f_runs = [run_thermal_agent(t, mode="fixed_v0_2") for t in tasks]
        sentry_sdk.flush()

        self.assertEqual(len(cap_v1.root_agent_spans), 12)
        self.assertEqual(len(cap_v2.root_agent_spans), 12)
        self.assertGreater(len(cap_v2.spans), 36)

        for r in f_runs:
            if r.claimed_valid:
                self.assertTrue(r.verified_safe_truth)

        summary = summarize_paired_runs(
            [r.__dict__ for r in b_runs],
            [r.__dict__ for r in f_runs],
        )
        self.assertEqual(summary.fixed_silent_unsafe_escapes, 0)
        self.assertGreater(summary.token_reduction_pct, 50.0)
        self.assertLess(exact_two_sided_sign_test_p(12, 0), 0.001)


if __name__ == "__main__":
    unittest.main()

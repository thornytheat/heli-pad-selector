"""Unit tests for pad_rank_verifier 6-mode invariance, fault replay, and memory baseline."""

from __future__ import annotations

import unittest

from heli_pad_selector.pad_rank_verifier import PadRankVerifier
from heli_pad_selector.sortie_site_in import SortieWindowSpec


class TestPadRankVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = PadRankVerifier()
        self.cutoff = 1712000600
        self.window = SortieWindowSpec(sortie_id="VERIFY-SORTIE", cutoff_ts_s=self.cutoff, policy_epoch=1)
        self.candidates = self.verifier.generate_synthetic_sortie(count=16, cutoff_ts_s=self.cutoff, seed=17)

    def test_six_mode_ranking_and_gradient_parity(self) -> None:
        report = self.verifier.verify_invariance(self.candidates, self.window)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.scenarios), 6)
        self.assertEqual(report.max_grad_micro_diff, 0)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_bias_diff, 1e-12)
        names = {sc.scenario_name for sc in report.scenarios}
        self.assertEqual(
            names,
            {"single_item", "micro_batch", "full_batch", "shuffled", "multi_sector", "padded_obstructed"},
        )

    def test_late_retraction_and_rollback_fence_isolation(self) -> None:
        faults = self.verifier.run_fault_replay(self.candidates, self.window)
        self.assertTrue(faults.all_passed)
        self.assertTrue(faults.retraction_exact_match)
        self.assertTrue(faults.rollback_epoch_bumped)
        self.assertTrue(faults.stale_gate_blocked)
        self.assertTrue(faults.stale_fold_blocked)
        self.assertTrue(faults.stale_grad_blocked)

    def test_linear_memory_baseline_probe(self) -> None:
        mem = self.verifier.probe_linear_memory(small_n=60, large_n=120, max_growth_ratio=3.5)
        self.assertTrue(mem.linear_bound_ok)
        self.assertGreater(mem.small_peak_kb, 0.0)
        self.assertGreater(mem.large_peak_kb, 0.0)

    def test_synthetic_sortie_is_deterministic_by_seed(self) -> None:
        a = self.verifier.generate_synthetic_sortie(count=10, seed=55)
        b = self.verifier.generate_synthetic_sortie(count=10, seed=55)
        self.assertEqual(a, b)
        self.assertEqual(len({item.sector_id for item in a}), 4)

    def test_parity_report_serialization(self) -> None:
        report = self.verifier.verify_invariance(self.candidates[:8], self.window)
        as_dict = report.to_dict()
        self.assertTrue(as_dict["passed"])
        self.assertEqual(len(as_dict["scenarios"]), 6)

    def test_fault_report_serialization(self) -> None:
        faults = self.verifier.run_fault_replay(self.candidates[:8], self.window)
        as_dict = faults.to_dict()
        self.assertTrue(as_dict["all_passed"])
        self.assertIn("retracted_site_id", as_dict["details"])


if __name__ == "__main__":
    unittest.main()

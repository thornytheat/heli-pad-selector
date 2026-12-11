"""Unit tests for dispatch_grad_acc micro-batch accumulation, clipping, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from heli_pad_selector.dispatch_grad_acc import (
    DispatchGradientAccumulator,
    GradientFenceError,
    GradScheduleConfig,
    RankingModelSnapshot,
)
from heli_pad_selector.rotor_hazard_gate import GatedSiteRecord


def _make_gated(idx: int, **kwargs) -> GatedSiteRecord:
    params = {
        "canonical_key": f"SEC::LZ-{idx:02d}::1000",
        "site_id": f"LZ-{idx:02d}",
        "sector_id": "RIDGE-NORTH",
        "captured_at_s": 1000 + idx,
        "standardized": (0.4 - idx * 0.25, -0.3 + idx * 0.15, 0.2 - idx * 0.1, 0.5 + idx * 0.12),
        "downdraft_confidence": 0.85,
        "label_suitability": 0.85 if idx % 2 == 0 else 0.25,
        "base_weight": 1.0,
        "attenuation_factor": 1.0,
        "gated_weight": 0.8 + (idx % 3) * 0.2,
        "risk_score": 0.15,
        "quarantined": False,
        "active_mask": 1,
        "hold_reason": "",
        "policy_epoch": 1,
    }
    params.update(kwargs)
    return GatedSiteRecord(**params)


class TestDispatchGradAcc(unittest.TestCase):
    def setUp(self) -> None:
        self.acc_svc = DispatchGradientAccumulator(GradScheduleConfig())
        self.snap = RankingModelSnapshot.initial(policy_epoch=1)

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        records = [_make_gated(i) for i in range(10)]
        full_acc = self.acc_svc.accumulate_micro_batch(self.snap, records)
        full_step = self.acc_svc.apply_accumulated_step(self.snap, full_acc)

        rolling = self.acc_svc.empty_accumulator(self.snap)
        for rec in records:
            rolling = self.acc_svc.accumulate_micro_batch(self.snap, [rec], prior=rolling)
        single_step = self.acc_svc.apply_accumulated_step(self.snap, rolling)

        parts = [
            self.acc_svc.accumulate_micro_batch(self.snap, records[i : i + 3])
            for i in range(0, len(records), 3)
        ]
        merged = self.acc_svc.merge_accumulators(list(reversed(parts)))
        merged_step = self.acc_svc.apply_accumulated_step(self.snap, merged)

        self.assertEqual(full_acc.grad_w_micro, rolling.grad_w_micro)
        self.assertEqual(full_acc.grad_b_micro, rolling.grad_b_micro)
        self.assertEqual(full_acc.grad_w_micro, merged.grad_w_micro)
        self.assertEqual(full_step.new_snapshot.weights, single_step.new_snapshot.weights)
        self.assertEqual(full_step.new_snapshot.weights, merged_step.new_snapshot.weights)
        self.assertEqual(full_step.new_snapshot.bias, merged_step.new_snapshot.bias)

    def test_l2_norm_clipping_and_wave_decay_schedule(self) -> None:
        tight_cfg = GradScheduleConfig(base_lr=0.10, decay_rate=0.25, min_lr=0.01, max_grad_norm=0.25)
        svc = DispatchGradientAccumulator(tight_cfg)
        extreme = [_make_gated(i, standardized=(8.0, -7.0, 6.0, -9.0), label_suitability=1.0) for i in range(4)]
        acc = svc.accumulate_micro_batch(self.snap, extreme)
        step = svc.apply_accumulated_step(self.snap, acc)

        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, 0.25)
        self.assertAlmostEqual(step.clipped_grad_norm, 0.25, places=6)
        self.assertAlmostEqual(svc.learning_rate_for_wave(0), 0.10, places=9)
        self.assertAlmostEqual(svc.learning_rate_for_wave(4), 0.05, places=9)
        self.assertAlmostEqual(svc.learning_rate_for_wave(1000), 0.01, places=9)

    def test_stale_version_and_policy_epoch_fence_rejects_step(self) -> None:
        records = [_make_gated(1), _make_gated(2)]
        acc_v1 = self.acc_svc.accumulate_micro_batch(self.snap, records)

        newer_ver = RankingModelSnapshot(
            version_id=2, policy_epoch=1, wave_index=1, weights=self.snap.weights, bias=self.snap.bias
        )
        with self.assertRaises(GradientFenceError):
            self.acc_svc.apply_accumulated_step(newer_ver, acc_v1)

        bumped_epoch = RankingModelSnapshot(
            version_id=1, policy_epoch=2, wave_index=0, weights=self.snap.weights, bias=self.snap.bias
        )
        with self.assertRaises(GradientFenceError):
            self.acc_svc.apply_accumulated_step(bumped_epoch, acc_v1)

    def test_stale_record_epoch_rejected_during_accumulation(self) -> None:
        epoch2_snap = RankingModelSnapshot.initial(policy_epoch=2)
        stale_rec = _make_gated(1, policy_epoch=1)
        with self.assertRaises(GradientFenceError):
            self.acc_svc.accumulate_micro_batch(epoch2_snap, [stale_rec])

    def test_masked_and_quarantined_records_ignored_in_gradients(self) -> None:
        clean = [_make_gated(1), _make_gated(2)]
        noisy = clean + [
            _make_gated(3, active_mask=0, gated_weight=0.0),
            _make_gated(4, quarantined=True, gated_weight=0.0, active_mask=0),
        ]
        a_clean = self.acc_svc.accumulate_micro_batch(self.snap, clean)
        a_noisy = self.acc_svc.accumulate_micro_batch(self.snap, noisy)
        self.assertEqual(a_clean.grad_w_micro, a_noisy.grad_w_micro)
        self.assertEqual(a_clean.grad_b_micro, a_noisy.grad_b_micro)
        self.assertEqual(a_clean.active_count, 2)

    def test_zero_active_samples_is_safe_noop(self) -> None:
        empty_acc = self.acc_svc.empty_accumulator(self.snap)
        step = self.acc_svc.apply_accumulated_step(self.snap, empty_acc)
        self.assertEqual(step.applied_count, 0)
        self.assertEqual(step.new_snapshot.weights, self.snap.weights)
        self.assertEqual(step.new_snapshot.bias, self.snap.bias)
        self.assertTrue(math.isfinite(step.mean_loss))

    def test_merge_rejects_mismatched_fence_or_duplicate_keys(self) -> None:
        r1 = _make_gated(1)
        acc_a = self.acc_svc.accumulate_micro_batch(self.snap, [r1])
        acc_dup = self.acc_svc.accumulate_micro_batch(self.snap, [r1])
        with self.assertRaises(GradientFenceError):
            self.acc_svc.merge_accumulators([acc_a, acc_dup])

        other_snap = RankingModelSnapshot.initial(policy_epoch=2)
        acc_other = self.acc_svc.accumulate_micro_batch(other_snap, [_make_gated(2, policy_epoch=2)])
        with self.assertRaises(GradientFenceError):
            self.acc_svc.merge_accumulators([acc_a, acc_other])


if __name__ == "__main__":
    unittest.main()

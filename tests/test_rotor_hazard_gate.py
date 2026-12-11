"""Unit tests for rotor_hazard_gate attenuation, quarantine, risk scaling, and epoch fencing."""

from __future__ import annotations

import math
import unittest

from heli_pad_selector.rotor_hazard_gate import (
    HazardGatePolicy,
    RotorHazardGate,
    StalePolicyEpochError,
)
from heli_pad_selector.wind_slope_norm import NormalizedSiteFeatures


def _make_normed(site_id: str, **kwargs) -> NormalizedSiteFeatures:
    params = {
        "canonical_key": f"SEC::{site_id}::1000",
        "site_id": site_id,
        "sector_id": "RIDGE-NORTH",
        "captured_at_s": 1000,
        "standardized": (0.2, -0.1, 0.3, 0.4),
        "z_norm": 0.55,
        "downdraft_confidence": 0.85,
        "wire_proximity_m": 210.0,
        "dust_index": 0.2,
        "label_suitability": 0.85,
        "effective_weight": 1.0,
        "active_mask": 1,
        "mask_reason": "",
        "policy_epoch": 1,
    }
    params.update(kwargs)
    return NormalizedSiteFeatures(**params)


class TestRotorHazardGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = RotorHazardGate(HazardGatePolicy(active_policy_epoch=1))

    def test_extreme_risk_scores_overflow_underflow_safe(self) -> None:
        pos_probs = self.gate.normalize_extreme_risk_scores([1200.0, 1198.0, 1195.0])
        neg_probs = self.gate.normalize_extreme_risk_scores([-1200.0, -1202.0, -1205.0])
        self.assertAlmostEqual(sum(pos_probs), 1.0, places=9)
        self.assertAlmostEqual(sum(neg_probs), 1.0, places=9)
        self.assertTrue(all(math.isfinite(p) for p in pos_probs + neg_probs))
        self.assertAlmostEqual(pos_probs[0], neg_probs[0], places=9)

    def test_wire_strike_and_brownout_quarantine_and_attenuation(self) -> None:
        clean = _make_normed("LZ-CLEAN", wire_proximity_m=220.0, dust_index=0.15, z_norm=0.8)
        attenuated = _make_normed("LZ-WARN", wire_proximity_m=60.0, dust_index=0.60, z_norm=1.2)
        wire_haz = _make_normed("LZ-WIRE", wire_proximity_m=18.0, dust_index=0.20, z_norm=0.7)
        dust_haz = _make_normed("LZ-DUST", wire_proximity_m=190.0, dust_index=0.92, z_norm=0.9)

        report = self.gate.evaluate_batch([clean, attenuated, wire_haz, dust_haz])
        self.assertEqual(report.attenuated_count, 1)
        self.assertEqual(report.quarantined_count, 2)
        self.assertEqual(len(report.holds), 2)
        by_id = {r.site_id: r for r in report.gated_records}
        self.assertEqual(by_id["LZ-CLEAN"].attenuation_factor, 1.0)
        self.assertLess(by_id["LZ-WARN"].attenuation_factor, 1.0)
        self.assertGreaterEqual(by_id["LZ-WARN"].attenuation_factor, self.gate.policy.min_attenuation_factor)
        self.assertTrue(by_id["LZ-WIRE"].quarantined)
        self.assertEqual(by_id["LZ-WIRE"].gated_weight, 0.0)
        self.assertIn("wire_strike_clearance", by_id["LZ-WIRE"].hold_reason)
        self.assertIn("severe_brownout_dust", by_id["LZ-DUST"].hold_reason)

    def test_extreme_terrain_z_norm_quarantines_outlier(self) -> None:
        outlier = _make_normed("LZ-OUTLIER", z_norm=7.2)
        report = self.gate.evaluate_batch([outlier])
        self.assertEqual(report.quarantined_count, 1)
        self.assertTrue(report.gated_records[0].quarantined)
        self.assertIn("extreme_terrain_outlier", report.gated_records[0].hold_reason)

    def test_stale_policy_epoch_rejected(self) -> None:
        self.gate.advance_policy_epoch(3)
        stale_site = _make_normed("LZ-STALE", policy_epoch=2)
        with self.assertRaises(StalePolicyEpochError):
            self.gate.evaluate_batch([stale_site], batch_policy_epoch=3)
        with self.assertRaises(StalePolicyEpochError):
            self.gate.evaluate_batch([_make_normed("LZ-NEW", policy_epoch=3)], batch_policy_epoch=2)

    def test_non_strict_stale_epoch_quarantines_without_throwing(self) -> None:
        soft_gate = RotorHazardGate(HazardGatePolicy(active_policy_epoch=4, strict_epoch_fence=False))
        stale_site = _make_normed("LZ-OLD", policy_epoch=2)
        report = soft_gate.evaluate_batch([stale_site])
        self.assertEqual(report.stale_rejected_count, 1)
        self.assertTrue(report.gated_records[0].quarantined)
        self.assertEqual(report.gated_records[0].gated_weight, 0.0)

    def test_masked_records_bypass_hazard_holds(self) -> None:
        masked = _make_normed("PAD_00", active_mask=0, mask_reason="padding_sentinel", wire_proximity_m=0.0, dust_index=1.0)
        report = self.gate.evaluate_batch([masked])
        self.assertEqual(report.quarantined_count, 0)
        self.assertEqual(len(report.holds), 0)
        self.assertEqual(report.gated_records[0].active_mask, 0)
        self.assertEqual(report.gated_records[0].gated_weight, 0.0)

    def test_cannot_regress_policy_epoch(self) -> None:
        self.gate.advance_policy_epoch(5)
        with self.assertRaises(StalePolicyEpochError):
            self.gate.advance_policy_epoch(4)


if __name__ == "__main__":
    unittest.main()

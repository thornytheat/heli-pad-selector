"""Unit tests for wind_slope_norm shifted centered moments and downdraft weighting."""

from __future__ import annotations

import math
import unittest

from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SortieSiteIngestor,
    SortieWindowSpec,
)
from heli_pad_selector.wind_slope_norm import NormalizationConfig, WindSlopeNormalizer


def _ingest_sites(sites: list[LandingZoneTelemetry]):
    ingestor = SortieSiteIngestor()
    win = SortieWindowSpec(sortie_id="NORM-TEST", cutoff_ts_s=2000, policy_epoch=1)
    return ingestor.ingest(sites, win)


class TestWindSlopeNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = WindSlopeNormalizer(NormalizationConfig())

    def test_shifted_moments_resist_catastrophic_cancellation(self) -> None:
        base_alt = 10_000_000.0
        sites = [
            LandingZoneTelemetry("LZ-1", "RIDGE-N", 1000, 3.0, base_alt + 1.0, 8.0, 150.0),
            LandingZoneTelemetry("LZ-2", "RIDGE-N", 1010, 5.0, base_alt + 2.0, 10.0, 160.0),
            LandingZoneTelemetry("LZ-3", "RIDGE-N", 1020, 7.0, base_alt + 3.0, 12.0, 170.0),
        ]
        sliced = _ingest_sites(sites)
        state = self.normalizer.summarize_records(sliced.records)
        self.assertAlmostEqual(state.means[1], base_alt + 2.0, places=6)
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(state.stds[1], expected_std, places=6)

    def test_empty_and_zero_variance_sector_guards(self) -> None:
        empty_state = self.normalizer.summarize_records(())
        self.assertTrue(empty_state.is_empty)
        self.assertEqual(empty_state.safe_scales, (1.0, 1.0, 1.0, 1.0))

        const_sites = [
            LandingZoneTelemetry("LZ-C1", "FLAT", 1000, 4.0, 5000.0, 9.0, 180.0),
            LandingZoneTelemetry("LZ-C2", "FLAT", 1010, 4.0, 5000.0, 9.0, 180.0),
        ]
        sliced = _ingest_sites(const_sites)
        const_state = self.normalizer.summarize_records(sliced.records)
        self.assertFalse(const_state.is_empty)
        self.assertEqual(len(const_state.collapsed_dims), 4)
        self.assertEqual(const_state.safe_scales, (1.0, 1.0, 1.0, 1.0))
        normed = self.normalizer.standardize_records(sliced.records, const_state)
        for item in normed:
            self.assertEqual(item.standardized, (0.0, 0.0, 0.0, 0.0))

    def test_moment_merge_is_associative_and_order_invariant(self) -> None:
        sites = [
            LandingZoneTelemetry(f"LZ-{i}", f"SEC-{i % 2}", 1000 + i, 2.0 + i * 0.9, 5000.0 + i * 115.5, 5.0 + i * 1.3, 120.0 + i * 8.0, sample_weight=0.8 + (i % 3) * 0.25)
            for i in range(9)
        ]
        sliced = _ingest_sites(sites)
        full_state = self.normalizer.summarize_records(sliced.records)
        chunk_states = [
            self.normalizer.summarize_records(sliced.records[i : i + 2])
            for i in range(0, len(sliced.records), 2)
        ]
        merged_fwd = self.normalizer.merge_states(chunk_states)
        merged_rev = self.normalizer.merge_states(list(reversed(chunk_states)))
        self.assertEqual(full_state.means, merged_fwd.means)
        self.assertEqual(full_state.stds, merged_fwd.stds)
        self.assertEqual(merged_fwd.means, merged_rev.means)
        self.assertEqual(merged_fwd.stds, merged_rev.stds)

    def test_extreme_downdraft_weights_no_overflow_or_nan(self) -> None:
        high_weights = self.normalizer.safe_downdraft_weights([1200.0, 1199.0, 1195.0])
        low_weights = self.normalizer.safe_downdraft_weights([-1200.0, -1201.0, -1205.0])
        self.assertAlmostEqual(sum(high_weights), 1.0, places=9)
        self.assertAlmostEqual(sum(low_weights), 1.0, places=9)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in high_weights + low_weights))
        self.assertAlmostEqual(high_weights[0], low_weights[0], places=9)

    def test_single_site_downdraft_probability_extremes(self) -> None:
        p_pos = self.normalizer.safe_downdraft_probability(1500.0)
        p_neg = self.normalizer.safe_downdraft_probability(-1500.0)
        self.assertEqual(p_pos, 1.0)
        self.assertGreaterEqual(p_neg, 0.0)
        self.assertTrue(math.isfinite(p_neg))

    def test_masked_records_contribute_zero_to_moments(self) -> None:
        clean = [
            LandingZoneTelemetry("LZ-1", "SEC", 1000, 3.0, 6000.0, 7.0, 170.0),
            LandingZoneTelemetry("LZ-2", "SEC", 1010, 6.0, 6400.0, 11.0, 150.0),
        ]
        with_masked = clean + [
            LandingZoneTelemetry("PAD_01", "SEC", 1020, 99.0, 99999.0, 99.0, 1.0, is_padding=True),
            LandingZoneTelemetry("LZ-OBS", "SEC", 1030, 88.0, 88888.0, 88.0, 2.0, obstructed=True),
        ]
        s_clean = self.normalizer.summarize_records(_ingest_sites(clean).records)
        s_masked = self.normalizer.summarize_records(_ingest_sites(with_masked).records)
        self.assertEqual(s_clean.means, s_masked.means)
        self.assertEqual(s_clean.stds, s_masked.stds)

    def test_standardize_records_batch_size_invariance(self) -> None:
        sites = [
            LandingZoneTelemetry(f"LZ-{i}", "SEC", 1000 + i, 2.5 + i, 5500.0 + i * 200.0, 6.0 + i * 1.5, 140.0 + i * 10.0)
            for i in range(6)
        ]
        sliced = _ingest_sites(sites)
        moments = self.normalizer.summarize_records(sliced.records)
        full_normed = self.normalizer.standardize_records(sliced.records, moments)
        single_normed = tuple(
            self.normalizer.standardize_records((rec,), moments)[0]
            for rec in sliced.records
        )
        self.assertEqual(full_normed, single_normed)


if __name__ == "__main__":
    unittest.main()

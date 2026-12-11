"""Unit tests for sortie_site_in causal cutoff, mask isolation, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SiteIngestionError,
    SortieSiteIngestor,
    SortieWindowSpec,
)


def _make_site(site_id: str, sector_id: str = "RIDGE-NORTH", ts: int = 1000, **kwargs) -> LandingZoneTelemetry:
    params = {
        "site_id": site_id,
        "sector_id": sector_id,
        "captured_at_s": ts,
        "slope_deg": 3.5,
        "density_alt_ft": 6100.0,
        "crosswind_kt": 9.0,
        "approach_clearance_m": 170.0,
        "wire_proximity_m": 200.0,
        "dust_index": 0.2,
        "label_suitability": 0.8,
        "sample_weight": 1.0,
        "obstructed": False,
        "is_padding": False,
        "policy_epoch": 1,
    }
    params.update(kwargs)
    return LandingZoneTelemetry(**params)


class TestSortieSiteIn(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = SortieSiteIngestor()
        self.window = SortieWindowSpec(sortie_id="S-101", cutoff_ts_s=1200, min_ts_s=500, policy_epoch=1)

    def test_causal_cutoff_rejects_future_telemetry(self) -> None:
        records = [
            _make_site("LZ-PAST", ts=1150),
            _make_site("LZ-EXACT", ts=1200),
            _make_site("LZ-FUTURE", ts=1201),
            _make_site("LZ-TOO-OLD", ts=499),
        ]
        sliced = self.ingestor.ingest(records, self.window)
        self.assertEqual(sliced.active_count, 2)
        self.assertEqual(sliced.causal_rejected_count, 2)
        kept_ids = [rec.site_id for rec in sliced.active_records()]
        self.assertEqual(kept_ids, ["LZ-EXACT", "LZ-PAST"])

    def test_padding_and_obstructed_mask_zero_contribution(self) -> None:
        records = [
            _make_site("LZ-GOOD", ts=1000, sample_weight=1.5),
            _make_site("LZ-BLOCKED", ts=1010, obstructed=True, sample_weight=2.0),
            _make_site("PAD_SLOT_0", ts=1020, is_padding=True, sample_weight=3.0),
            _make_site("SENTINEL_EMPTY", ts=1030, sample_weight=4.0),
        ]
        sliced = self.ingestor.ingest(records, self.window)
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.masked_count, 3)
        for rec in sliced.records:
            if rec.site_id == "LZ-GOOD":
                self.assertEqual(rec.active_mask, 1)
                self.assertEqual(rec.effective_weight, 1.5)
            else:
                self.assertEqual(rec.active_mask, 0)
                self.assertEqual(rec.effective_weight, 0.0)
                self.assertTrue(bool(rec.mask_reason))

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        a = _make_site("LZ-02", sector_id="RIDGE-NORTH", ts=1050)
        b = _make_site("LZ-01", sector_id="CANYON-WEST", ts=1040)
        c = _make_site("LZ-03", sector_id="RIDGE-NORTH", ts=1020)
        forward = self.ingestor.ingest([a, b, c], self.window)
        reversed_slice = self.ingestor.ingest([c, b, a], self.window)
        self.assertEqual([r.canonical_key for r in forward.records], [r.canonical_key for r in reversed_slice.records])
        self.assertEqual(forward.slice_digest, reversed_slice.slice_digest)

    def test_non_finite_and_invalid_weights_rejected(self) -> None:
        records = [
            _make_site("LZ-OK", ts=1000),
            _make_site("LZ-NAN", ts=1005, slope_deg=math.nan),
            _make_site("LZ-INF", ts=1006, crosswind_kt=math.inf),
            _make_site("LZ-NEG-W", ts=1007, sample_weight=-0.5),
            _make_site("LZ-BAD-LABEL", ts=1008, label_suitability=1.4),
        ]
        sliced = self.ingestor.ingest(records, self.window)
        self.assertEqual(sliced.active_count, 1)
        self.assertEqual(sliced.invalid_rejected_count, 4)

    def test_sector_scope_filtering_and_partitioning(self) -> None:
        scoped_window = SortieWindowSpec(
            sortie_id="S-SCOPED",
            cutoff_ts_s=1200,
            allowed_sectors=("CANYON-WEST", "RIDGE-NORTH"),
        )
        records = [
            _make_site("LZ-A", sector_id="RIDGE-NORTH", ts=900),
            _make_site("LZ-B", sector_id="CANYON-WEST", ts=910),
            _make_site("LZ-OUT", sector_id="OUT-OF-BOUNDS", ts=920),
        ]
        sliced = self.ingestor.ingest(records, scoped_window)
        self.assertEqual(sliced.active_count, 2)
        self.assertEqual(sliced.invalid_rejected_count, 1)
        parts = self.ingestor.partition_by_sector(sliced)
        self.assertEqual(list(parts.keys()), ["CANYON-WEST", "RIDGE-NORTH"])

    def test_micro_batch_slicing_and_validation(self) -> None:
        records = [_make_site(f"LZ-{i:02d}", ts=900 + i) for i in range(7)]
        sliced = self.ingestor.ingest(records, self.window)
        chunks = self.ingestor.slice_micro_batches(sliced, micro_batch_size=3)
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])
        with self.assertRaises(SiteIngestionError):
            self.ingestor.slice_micro_batches(sliced, micro_batch_size=0)

    def test_from_dict_and_window_validation(self) -> None:
        raw = {
            "site_id": "LZ-DICT",
            "sector_id": "RIDGE-EAST",
            "captured_at_s": 1000,
            "slope_deg": 4.2,
            "density_alt_ft": 6200.0,
            "crosswind_kt": 7.5,
            "approach_clearance_m": 190.0,
        }
        parsed = LandingZoneTelemetry.from_dict(raw, default_epoch=3)
        self.assertEqual(parsed.policy_epoch, 3)
        with self.assertRaises(SiteIngestionError):
            SortieWindowSpec(sortie_id="BAD", cutoff_ts_s=100, min_ts_s=200).validate()
        with self.assertRaises(SiteIngestionError):
            LandingZoneTelemetry.from_dict({"site_id": "MISSING_FIELDS"})


if __name__ == "__main__":
    unittest.main()

"""Unit tests for sector_shard_fold exact micro-unit accumulation and late-site retraction."""

from __future__ import annotations

import random
import unittest

from heli_pad_selector.rotor_hazard_gate import GatedSiteRecord
from heli_pad_selector.sector_shard_fold import (
    MICRO_SCALE,
    SectorFoldError,
    SectorShardFolder,
)


def _make_gated(idx: int, sector: str = "RIDGE-NORTH", **kwargs) -> GatedSiteRecord:
    params = {
        "canonical_key": f"{sector}::LZ-{idx:02d}::1000",
        "site_id": f"LZ-{idx:02d}",
        "sector_id": sector,
        "captured_at_s": 1000 + idx,
        "standardized": (-0.5 + idx * 0.17, 0.3 - idx * 0.11, -0.2 + idx * 0.09, 0.8 - idx * 0.13),
        "downdraft_confidence": 0.8,
        "label_suitability": 0.75,
        "base_weight": 1.0,
        "attenuation_factor": 1.0,
        "gated_weight": 0.9 + (idx % 4) * 0.15,
        "risk_score": 0.1 + (idx % 3) * 0.05,
        "quarantined": False,
        "active_mask": 1,
        "hold_reason": "",
        "policy_epoch": 1,
    }
    params.update(kwargs)
    return GatedSiteRecord(**params)


class TestSectorShardFold(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = SectorShardFolder()
        self.weights = (-0.45, -0.25, -0.40, 0.55)
        self.bias = 0.15

    def test_order_partition_and_batch_size_invariance(self) -> None:
        records = [_make_gated(i, sector=f"SEC-{i % 3}") for i in range(12)]
        full = self.folder.fold_records(records, self.weights, self.bias, policy_epoch=1)

        singles = [self.folder.fold_records([rec], self.weights, self.bias, policy_epoch=1) for rec in records]
        merged_single = self.folder.merge_states(singles)

        rng = random.Random(123)
        shuffled = list(records)
        rng.shuffle(shuffled)
        micro = [
            self.folder.fold_records(shuffled[i : i + 3], self.weights, self.bias, policy_epoch=1)
            for i in range(0, len(shuffled), 3)
        ]
        merged_micro = self.folder.merge_states(micro)

        self.assertEqual(full.state_digest, merged_single.state_digest)
        self.assertEqual(full.state_digest, merged_micro.state_digest)
        self.assertEqual(full.weighted_score_sum_micro, merged_single.weighted_score_sum_micro)
        self.assertEqual(full.weighted_feature_sums_micro, merged_micro.weighted_feature_sums_micro)
        self.assertEqual(self.folder.rank_sites(full), self.folder.rank_sites(merged_micro))

    def test_late_site_retraction_restores_exact_state(self) -> None:
        records = [_make_gated(i, sector=f"SEC-{i % 2}") for i in range(8)]
        full = self.folder.fold_records(records, self.weights, self.bias, policy_epoch=1)
        retracted = self.folder.retract_sites(full, ["LZ-03", "LZ-06"])
        clean_without = self.folder.fold_records(
            [r for r in records if r.site_id not in {"LZ-03", "LZ-06"}],
            self.weights,
            self.bias,
            policy_epoch=1,
        )
        self.assertEqual(retracted.active_count, 6)
        self.assertEqual(retracted.state_digest, clean_without.state_digest)
        self.assertEqual(retracted.total_weight_micro, clean_without.total_weight_micro)
        self.assertEqual(retracted.weighted_score_sum_micro, clean_without.weighted_score_sum_micro)
        self.assertEqual(retracted.weighted_feature_sums_micro, clean_without.weighted_feature_sums_micro)

    def test_quarantined_and_masked_records_contribute_zero(self) -> None:
        active = [_make_gated(1), _make_gated(2)]
        extras = [
            _make_gated(3, quarantined=True, gated_weight=0.0, active_mask=0),
            _make_gated(4, active_mask=0, gated_weight=0.0),
        ]
        s_clean = self.folder.fold_records(active, self.weights, self.bias, policy_epoch=1)
        s_mixed = self.folder.fold_records(active + extras, self.weights, self.bias, policy_epoch=1)
        self.assertEqual(s_clean.state_digest, s_mixed.state_digest)
        self.assertEqual(s_mixed.active_count, 2)

    def test_epoch_mismatch_rejected_on_fold_and_merge(self) -> None:
        stale = _make_gated(1, policy_epoch=1)
        with self.assertRaises(SectorFoldError):
            self.folder.fold_records([stale], self.weights, self.bias, policy_epoch=2)

        st1 = self.folder.fold_records([_make_gated(1, policy_epoch=1)], self.weights, self.bias, policy_epoch=1)
        st2 = self.folder.fold_records([_make_gated(2, policy_epoch=2)], self.weights, self.bias, policy_epoch=2)
        with self.assertRaises(SectorFoldError):
            self.folder.merge_states([st1, st2])

    def test_deterministic_tie_breaking_in_rankings(self) -> None:
        r_b = _make_gated(2, sector="RIDGE-B", standardized=(0.0, 0.0, 0.0, 0.0), risk_score=0.1)
        r_a = _make_gated(1, sector="RIDGE-A", standardized=(0.0, 0.0, 0.0, 0.0), risk_score=0.1)
        state = self.folder.fold_records([r_b, r_a], self.weights, self.bias, policy_epoch=1)
        ranking = self.folder.rank_sites(state)
        self.assertEqual([e.site_id for e in ranking], ["LZ-01", "LZ-02"])
        self.assertEqual(ranking[0].score_micro, ranking[1].score_micro)

    def test_serialize_and_deserialize_roundtrip_exact(self) -> None:
        records = [_make_gated(i) for i in range(5)]
        state = self.folder.fold_records(records, self.weights, self.bias, policy_epoch=1)
        payload = self.folder.serialize_state(state)
        restored = self.folder.deserialize_state(payload)
        self.assertEqual(state.state_digest, restored.state_digest)
        self.assertEqual(state.weighted_score_sum_micro, restored.weighted_score_sum_micro)
        self.assertEqual(state.site_scores_micro, restored.site_scores_micro)

    def test_micro_unit_precision_scale(self) -> None:
        self.assertEqual(MICRO_SCALE, 1_000_000_000)
        empty = self.folder.empty_state(policy_epoch=1)
        self.assertEqual(empty.weighted_mean_score(), 0.0)
        self.assertEqual(empty.weighted_feature_means(), (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()

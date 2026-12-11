"""Unit tests for airfield_ckpt_wal SQLite WAL ledger, locking, retraction, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from heli_pad_selector.airfield_ckpt_wal import (
    AirfieldCheckpointLedger,
    CheckpointLedgerError,
    IdempotencyConflictError,
    OptimisticLockError,
)
from heli_pad_selector.dispatch_grad_acc import DispatchGradientAccumulator
from heli_pad_selector.rotor_hazard_gate import GatedSiteRecord, HazardHoldRecord
from heli_pad_selector.sector_shard_fold import SectorShardFolder


def _make_gated(idx: int, epoch: int = 1) -> GatedSiteRecord:
    return GatedSiteRecord(
        f"SEC::LZ-{idx:02d}::1000", f"LZ-{idx:02d}", "RIDGE-NORTH", 1000 + idx,
        (0.1 * idx, -0.2, 0.3, 0.4), 0.85, 0.8, 1.0, 1.0, 1.0, 0.1, False, 1, "", epoch,
    )


class TestAirfieldCkptWal(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = SectorShardFolder()
        self.grad_svc = DispatchGradientAccumulator()

    def _prepare_wave(self, ledger: AirfieldCheckpointLedger, indices: list[int]):
        snap = ledger.get_active_version().to_snapshot()
        recs = [_make_gated(i, epoch=snap.policy_epoch) for i in indices]
        fold_state = self.folder.fold_records(recs, snap.weights, snap.bias, snap.policy_epoch)
        step = self.grad_svc.apply_accumulated_step(snap, self.grad_svc.accumulate_micro_batch(snap, recs))
        return snap, fold_state, step

    def test_idempotent_commit_and_optimistic_version_conflict(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            snap, fold_state, step = self._prepare_wave(ledger, [1, 2, 3])
            first = ledger.commit_wave("wave-alpha", snap.version_id, step, fold_state, (), "digest-alpha", self.folder)
            self.assertFalse(first.idempotent_replay)
            self.assertEqual(first.version_id, 2)

            replay = ledger.commit_wave("wave-alpha", snap.version_id, step, fold_state, (), "digest-alpha", self.folder)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_id, first.version_id)

            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_wave("wave-alpha", first.version_id, step, fold_state, (), "digest-different", self.folder)
            with self.assertRaises(OptimisticLockError):
                ledger.commit_wave("wave-beta", 1, step, fold_state, (), "digest-beta", self.folder)
        finally:
            ledger.close()

    def test_wal_file_mode_and_rollback_bumps_policy_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ledger = AirfieldCheckpointLedger(os.path.join(tmp_dir, "airfield.sqlite3"))
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                v1 = ledger.get_active_version()
                _, fold_state, step = self._prepare_wave(ledger, [1, 2])
                c1 = ledger.commit_wave("wave-1", v1.version_id, step, fold_state, (), "d1", self.folder)
                self.assertEqual(c1.version_id, 2)

                rb = ledger.rollback_to_version(v1.version_id)
                self.assertEqual((rb.new_version_id, rb.new_policy_epoch), (3, 2))
                self.assertEqual((rb.snapshot.weights, rb.snapshot.bias), (v1.weights, v1.bias))
                active = ledger.get_active_version()
                self.assertEqual((active.version_id, active.rolled_back_from), (3, 2))
            finally:
                ledger.close()

    def test_late_site_retraction_persisted_in_wal(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_all, step = self._prepare_wave(ledger, [1, 2, 3, 4])
            c1 = ledger.commit_wave("wave-retract-src", v1.version_id, step, fold_all, (), "d-src", self.folder)
            retract = ledger.retract_from_commit("retract-lz04", "wave-retract-src", c1.version_id, ["LZ-04"], self.folder)
            self.assertFalse(retract.idempotent_replay)
            self.assertEqual((retract.retracted_count, retract.remaining_active_count), (1, 3))

            expected_clean = self.folder.fold_records([_make_gated(i) for i in [1, 2, 3]], v1.weights, v1.bias, v1.policy_epoch)
            self.assertEqual(retract.new_state_digest, expected_clean.state_digest)

            replay = ledger.retract_from_commit("retract-lz04", "wave-retract-src", c1.version_id, ["LZ-04"], self.folder)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_id, retract.version_id)
        finally:
            ledger.close()

    def test_hazard_holds_persisted_and_queryable(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            snap, fold_state, step = self._prepare_wave(ledger, [1, 2])
            holds = (
                HazardHoldRecord("LZ-WIRE", "RIDGE-NORTH", "wire_strike_clearance", 0.91, 1, 1005),
                HazardHoldRecord("LZ-DUST", "CANYON-WEST", "severe_brownout_dust", 0.87, 1, 1006),
            )
            receipt = ledger.commit_wave("wave-holds", snap.version_id, step, fold_state, holds, "d-holds", self.folder)
            self.assertEqual(receipt.hold_count, 2)
            rows = ledger.list_holds("wave-holds")
            self.assertEqual((len(rows), rows[0]["site_id"]), (2, "LZ-WIRE"))
        finally:
            ledger.close()

    def test_stale_policy_epoch_rejected_at_commit(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_state, step = self._prepare_wave(ledger, [1, 2])
            ledger.commit_wave("w1", v1.version_id, step, fold_state, (), "d1", self.folder)
            rb = ledger.rollback_to_version(v1.version_id)
            with self.assertRaises(OptimisticLockError):
                ledger.commit_wave("w-stale-epoch", rb.new_version_id, step, fold_state, (), "d-stale", self.folder)
        finally:
            ledger.close()

    def test_rollback_unknown_version_raises_ledger_error(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            with self.assertRaises(CheckpointLedgerError):
                ledger.rollback_to_version(999)
        finally:
            ledger.close()

    def test_list_versions_tracks_full_history(self) -> None:
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            v1, fold_state, step = self._prepare_wave(ledger, [1, 2])
            ledger.commit_wave("w1", v1.version_id, step, fold_state, (), "d1", self.folder)
            ledger.rollback_to_version(1)
            versions = ledger.list_versions()
            self.assertEqual(len(versions), 3)
            self.assertEqual([v.is_active for v in versions], [False, False, True])
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()

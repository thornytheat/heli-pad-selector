"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE locking, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Sequence

from heli_pad_selector.airfield_ckpt_wal.contracts import (
    AirfieldVersionRecord,
    CheckpointLedgerError,
    CommitReceipt,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionReceipt,
    RollbackReceipt,
)
from heli_pad_selector.dispatch_grad_acc.contracts import GradientStepResult, RankingModelSnapshot
from heli_pad_selector.rotor_hazard_gate.contracts import HazardHoldRecord
from heli_pad_selector.sector_shard_fold.contracts import SectorAccumulatorState
from heli_pad_selector.sector_shard_fold.service import SectorShardFolder

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS airfield_versions ("
    "version_id INTEGER PRIMARY KEY AUTOINCREMENT, policy_epoch INTEGER NOT NULL, "
    "wave_index INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, "
    "state_digest TEXT NOT NULL, is_active INTEGER NOT NULL, rolled_back_from INTEGER, created_at_s INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS sortie_commits ("
    "commit_key TEXT PRIMARY KEY, version_id INTEGER NOT NULL, policy_epoch INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, sector_count INTEGER NOT NULL, active_site_count INTEGER NOT NULL, "
    "retracted_count INTEGER NOT NULL, grad_micro_json TEXT NOT NULL, fold_state_json TEXT NOT NULL, "
    "status TEXT NOT NULL, created_at_s INTEGER NOT NULL, FOREIGN KEY (version_id) REFERENCES airfield_versions(version_id));"
    "CREATE TABLE IF NOT EXISTS hazard_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL, site_id TEXT NOT NULL, "
    "sector_id TEXT NOT NULL, reason TEXT NOT NULL, risk_score REAL NOT NULL, policy_epoch INTEGER NOT NULL, "
    "created_at_s INTEGER NOT NULL, FOREIGN KEY (commit_key) REFERENCES sortie_commits(commit_key));"
)

_INSERT_COMMIT_SQL = (
    "INSERT INTO sortie_commits (commit_key, version_id, policy_epoch, payload_digest, sector_count, "
    "active_site_count, retracted_count, grad_micro_json, fold_state_json, status, created_at_s) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


class AirfieldCheckpointLedger:
    """Thread-safe SQLite WAL ledger managing version checkpoints, commits, and holds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_database()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_database(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            if self._conn.execute("SELECT COUNT(*) AS cnt FROM airfield_versions").fetchone()["cnt"] == 0:
                init_snap = RankingModelSnapshot.initial(policy_epoch=1)
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._insert_version(init_snap, "genesis_airfield_state", None, int(time.time()))
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise
            return str(mode_row[0]).lower() if mode_row else "unknown"

    def _insert_version(
        self, snap: RankingModelSnapshot, state_digest: str, rolled_back_from: int | None, now_s: int
    ) -> int:
        self._conn.execute("UPDATE airfield_versions SET is_active = 0 WHERE is_active = 1")
        cur = self._conn.execute(
            "INSERT INTO airfield_versions (policy_epoch, wave_index, weights_json, bias, state_digest, is_active, rolled_back_from, created_at_s) "
            "VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
            (snap.policy_epoch, snap.wave_index, json.dumps(list(snap.weights)), snap.bias, state_digest, rolled_back_from, now_s),
        )
        return int(cur.lastrowid)

    def _row_to_version(self, row: sqlite3.Row) -> AirfieldVersionRecord:
        w = json.loads(row["weights_json"])
        rb = int(row["rolled_back_from"]) if row["rolled_back_from"] is not None else None
        return AirfieldVersionRecord(
            int(row["version_id"]), int(row["policy_epoch"]), int(row["wave_index"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), float(row["bias"]),
            str(row["state_digest"]), bool(row["is_active"]), rb, int(row["created_at_s"]),
        )

    def _active_row_unlocked(self) -> AirfieldVersionRecord:
        row = self._conn.execute(
            "SELECT * FROM airfield_versions WHERE is_active = 1 ORDER BY version_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise CheckpointLedgerError("No active version found in airfield_versions")
        return self._row_to_version(row)

    def _version_digest_unlocked(self, version_id: int) -> str:
        row = self._conn.execute("SELECT state_digest FROM airfield_versions WHERE version_id = ?", (version_id,)).fetchone()
        return str(row["state_digest"]) if row else ""

    def get_active_version(self) -> AirfieldVersionRecord:
        """Fetch the currently active airfield model version."""
        with self._lock:
            return self._active_row_unlocked()

    def get_version_record(self, version_id: int) -> AirfieldVersionRecord | None:
        """Fetch a specific airfield version row by id, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM airfield_versions WHERE version_id = ?", (int(version_id),)
            ).fetchone()
            return self._row_to_version(row) if row is not None else None

    def list_versions(self, limit: int = 50) -> tuple[AirfieldVersionRecord, ...]:
        """List historical and active versions in ascending version_id order."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM airfield_versions ORDER BY version_id ASC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return tuple(self._row_to_version(row) for row in rows)

    def list_holds(self, commit_key: str | None = None) -> tuple[dict[str, Any], ...]:
        """List persisted rotor hazard quarantine holds."""
        with self._lock:
            if commit_key:
                rows = self._conn.execute(
                    "SELECT * FROM hazard_holds WHERE commit_key = ? ORDER BY hold_id ASC", (commit_key,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM hazard_holds ORDER BY hold_id ASC").fetchall()
            return tuple(dict(row) for row in rows)

    def get_commit(self, commit_key: str) -> dict[str, Any] | None:
        """Fetch a persisted sortie commit row as a dict, or ``None`` when unknown."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sortie_commits WHERE commit_key = ?", (commit_key,)
            ).fetchone()
            return dict(row) if row is not None else None

    def commit_wave(
        self,
        commit_key: str,
        expected_version_id: int,
        step_result: GradientStepResult,
        fold_state: SectorAccumulatorState,
        holds: Sequence[HazardHoldRecord],
        payload_digest: str,
        folder: SectorShardFolder,
        wave_meta: dict[str, Any] | None = None,
    ) -> CommitReceipt:
        """Atomically commit a sortie gradient wave with BEGIN IMMEDIATE optimistic locking."""
        if not commit_key.strip():
            raise CheckpointLedgerError("commit_key must be non-empty")
        now_s = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM sortie_commits WHERE commit_key = ?", (commit_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(f"commit_key '{commit_key}' payload digest mismatch")
                    hold_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM hazard_holds WHERE commit_key = ?", (commit_key,)).fetchone()["cnt"]
                    digest = self._version_digest_unlocked(int(existing["version_id"]))
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        commit_key, int(existing["version_id"]), int(existing["policy_epoch"]),
                        digest, int(existing["active_site_count"]), int(hold_cnt), True,
                    )

                active = self._active_row_unlocked()
                if active.version_id != expected_version_id:
                    raise OptimisticLockError(f"Expected version {expected_version_id}, active is {active.version_id}")
                if fold_state.policy_epoch < active.policy_epoch or step_result.new_snapshot.policy_epoch < active.policy_epoch:
                    raise OptimisticLockError(f"Stale policy epoch {fold_state.policy_epoch} < {active.policy_epoch}")

                snap = step_result.new_snapshot
                new_ver_id = self._insert_version(snap, fold_state.state_digest, None, now_s)
                grad_payload = {
                    "grad_w_micro": list(step_result.grad_w_micro), "grad_b_micro": step_result.grad_b_micro,
                    "effective_lr": step_result.effective_lr, "was_clipped": step_result.was_clipped,
                }
                if wave_meta:
                    grad_payload["wave_meta"] = wave_meta
                grad_json = json.dumps(grad_payload, sort_keys=True)
                self._conn.execute(
                    _INSERT_COMMIT_SQL,
                    (
                        commit_key, new_ver_id, snap.policy_epoch, payload_digest,
                        len(fold_state.sector_weight_micro), fold_state.active_count, len(fold_state.retracted_keys),
                        grad_json, json.dumps(folder.serialize_state(fold_state), sort_keys=True), "COMMITTED", now_s,
                    ),
                )
                for hold in holds:
                    self._conn.execute(
                        "INSERT INTO hazard_holds (commit_key, site_id, sector_id, reason, risk_score, policy_epoch, created_at_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (commit_key, hold.site_id, hold.sector_id, hold.reason, hold.risk_score, hold.policy_epoch, now_s),
                    )
                self._conn.execute("COMMIT")
                return CommitReceipt(commit_key, new_ver_id, snap.policy_epoch, fold_state.state_digest, fold_state.active_count, len(holds), False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_from_commit(
        self,
        retract_commit_key: str,
        source_commit_key: str,
        expected_version_id: int,
        site_ids: Sequence[str],
        folder: SectorShardFolder,
    ) -> RetractionReceipt:
        """Apply exact late-site retraction to a committed fold state under BEGIN IMMEDIATE."""
        now_s = int(time.time())
        retract_digest = json.dumps({"source": source_commit_key, "sites": sorted(set(site_ids))}, sort_keys=True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM sortie_commits WHERE commit_key = ?", (retract_commit_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != retract_digest:
                        raise IdempotencyConflictError(f"retract_commit_key '{retract_commit_key}' payload mismatch")
                    digest = self._version_digest_unlocked(int(existing["version_id"]))
                    self._conn.execute("COMMIT")
                    return RetractionReceipt(
                        retract_commit_key, source_commit_key, int(existing["version_id"]), int(existing["policy_epoch"]),
                        int(existing["retracted_count"]), int(existing["active_site_count"]), digest, True,
                    )

                active = self._active_row_unlocked()
                if active.version_id != expected_version_id:
                    raise OptimisticLockError(f"Expected version {expected_version_id}, active is {active.version_id}")
                src = self._conn.execute("SELECT * FROM sortie_commits WHERE commit_key = ?", (source_commit_key,)).fetchone()
                if src is None:
                    raise CheckpointLedgerError(f"Unknown source_commit_key '{source_commit_key}'")

                retracted = folder.retract_sites(folder.deserialize_state(json.loads(src["fold_state_json"])), site_ids)
                new_ver_id = self._insert_version(active.to_snapshot(), retracted.state_digest, None, now_s)
                self._conn.execute(
                    _INSERT_COMMIT_SQL,
                    (
                        retract_commit_key, new_ver_id, active.policy_epoch, retract_digest,
                        len(retracted.sector_weight_micro), retracted.active_count, len(retracted.retracted_keys),
                        "{}", json.dumps(folder.serialize_state(retracted), sort_keys=True), "RETRACTED", now_s,
                    ),
                )
                self._conn.execute("COMMIT")
                return RetractionReceipt(
                    retract_commit_key, source_commit_key, new_ver_id, active.policy_epoch,
                    len(retracted.retracted_keys), retracted.active_count, retracted.state_digest, False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version_id: int) -> RollbackReceipt:
        """Restore weights from target_version_id and monotonically bump policy_epoch."""
        now_s = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._active_row_unlocked()
                target_row = self._conn.execute("SELECT * FROM airfield_versions WHERE version_id = ?", (target_version_id,)).fetchone()
                if target_row is None:
                    raise CheckpointLedgerError(f"Target version {target_version_id} not found")
                target = self._row_to_version(target_row)
                new_epoch = max(active.policy_epoch, target.policy_epoch) + 1
                new_ver_id = self._insert_version(
                    RankingModelSnapshot(0, new_epoch, target.wave_index, target.weights, target.bias),
                    target.state_digest, active.version_id, now_s,
                )
                self._conn.execute("COMMIT")
                snap = RankingModelSnapshot(new_ver_id, new_epoch, target.wave_index, target.weights, target.bias)
                return RollbackReceipt(new_ver_id, active.version_id, target.version_id, new_epoch, snap, target.state_digest)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

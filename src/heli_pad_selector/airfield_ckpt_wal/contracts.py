"""Data contracts for SQLite WAL airfield checkpoint ledger and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass

from heli_pad_selector.dispatch_grad_acc.contracts import RankingModelSnapshot


class CheckpointLedgerError(RuntimeError):
    """Base error for airfield checkpoint ledger operations."""


class OptimisticLockError(CheckpointLedgerError):
    """Raised when expected active version or policy epoch does not match ledger head."""


class IdempotencyConflictError(CheckpointLedgerError):
    """Raised when an existing commit_key is reused with a conflicting payload digest."""


@dataclass(frozen=True)
class AirfieldVersionRecord:
    """Persisted checkpoint row from the airfield_versions table."""

    version_id: int
    policy_epoch: int
    wave_index: int
    weights: tuple[float, float, float, float]
    bias: float
    state_digest: str
    is_active: bool
    rolled_back_from: int | None
    created_at_s: int

    def to_snapshot(self) -> RankingModelSnapshot:
        """Convert persisted version row to a live RankingModelSnapshot."""
        return RankingModelSnapshot(
            version_id=self.version_id,
            policy_epoch=self.policy_epoch,
            wave_index=self.wave_index,
            weights=self.weights,
            bias=self.bias,
        )


@dataclass(frozen=True)
class CommitReceipt:
    """Result returned by an idempotent BEGIN IMMEDIATE sortie wave commit."""

    commit_key: str
    version_id: int
    policy_epoch: int
    state_digest: str
    active_site_count: int
    hold_count: int
    idempotent_replay: bool


@dataclass(frozen=True)
class RetractionReceipt:
    """Result returned after exact late-site retraction from a committed fold state."""

    retract_commit_key: str
    source_commit_key: str
    version_id: int
    policy_epoch: int
    retracted_count: int
    remaining_active_count: int
    new_state_digest: str
    idempotent_replay: bool


@dataclass(frozen=True)
class RollbackReceipt:
    """Result returned after version rollback with monotonic policy-epoch fence bump."""

    new_version_id: int
    previous_version_id: int
    restored_from_version_id: int
    new_policy_epoch: int
    snapshot: RankingModelSnapshot
    state_digest: str

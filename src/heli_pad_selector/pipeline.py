"""End-to-end orchestration pipeline for rescue helicopter landing-zone selection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

from heli_pad_selector.airfield_ckpt_wal import (
    AirfieldCheckpointLedger,
    CommitReceipt,
    RetractionReceipt,
    RollbackReceipt,
)
from heli_pad_selector.dispatch_grad_acc import DispatchGradientAccumulator, GradScheduleConfig
from heli_pad_selector.rotor_hazard_gate import HazardGatePolicy, RotorHazardGate
from heli_pad_selector.sector_shard_fold import SectorShardFolder, SiteRankingEntry
from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SortieSiteIngestor,
    SortieWindowSpec,
)
from heli_pad_selector.wind_slope_norm import NormalizationConfig, WindSlopeNormalizer


@dataclass(frozen=True)
class SortieCommitSummary:
    """Structured outcome of committing a rescue sortie landing-zone wave."""

    commit_key: str
    sortie_id: str
    version_id: int
    policy_epoch: int
    active_site_count: int
    masked_count: int
    causal_rejected_count: int
    quarantined_count: int
    attenuated_count: int
    idempotent_replay: bool
    state_digest: str
    effective_lr: float
    was_clipped: bool
    rankings: tuple[SiteRankingEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_key": self.commit_key,
            "sortie_id": self.sortie_id,
            "version_id": self.version_id,
            "policy_epoch": self.policy_epoch,
            "active_site_count": self.active_site_count,
            "masked_count": self.masked_count,
            "causal_rejected_count": self.causal_rejected_count,
            "quarantined_count": self.quarantined_count,
            "attenuated_count": self.attenuated_count,
            "idempotent_replay": self.idempotent_replay,
            "state_digest": self.state_digest,
            "effective_lr": round(self.effective_lr, 6),
            "was_clipped": self.was_clipped,
            "rankings": [
                {
                    "site_id": e.site_id,
                    "sector_id": e.sector_id,
                    "score": round(e.score, 6),
                    "score_micro": e.score_micro,
                    "weight_micro": e.weight_micro,
                    "risk_score": round(e.risk_score, 6),
                }
                for e in self.rankings
            ],
        }


class HeliPadSelectionPipeline:
    """Coordinates causal ingestion, shifted scaling, hazard gating, folding, and WAL commit."""

    def __init__(
        self,
        db_path: str = ":memory:",
        norm_config: NormalizationConfig | None = None,
        hazard_policy: HazardGatePolicy | None = None,
        grad_config: GradScheduleConfig | None = None,
    ) -> None:
        self._ledger = AirfieldCheckpointLedger(db_path=db_path)
        active = self._ledger.get_active_version()
        base_policy = hazard_policy or HazardGatePolicy(active_policy_epoch=active.policy_epoch)
        self._ingestor = SortieSiteIngestor()
        self._normalizer = WindSlopeNormalizer(norm_config)
        self._hazard_gate = RotorHazardGate(base_policy)
        self._sync_gate_epoch(active.policy_epoch)
        self._folder = SectorShardFolder()
        self._grad_acc = DispatchGradientAccumulator(grad_config)

    @property
    def ledger(self) -> AirfieldCheckpointLedger:
        return self._ledger

    def close(self) -> None:
        self._ledger.close()

    def _sync_gate_epoch(self, policy_epoch: int) -> None:
        if policy_epoch > self._hazard_gate.policy.active_policy_epoch:
            self._hazard_gate.advance_policy_epoch(policy_epoch)

    def _compute_payload_digest(
        self, sortie_id: str, cutoff_ts_s: int, policy_epoch: int, candidates: Sequence[LandingZoneTelemetry]
    ) -> str:
        canonical_items = sorted(
            (
                i.sector_id, i.site_id, i.captured_at_s, round(i.slope_deg, 6), round(i.density_alt_ft, 6),
                round(i.crosswind_kt, 6), round(i.approach_clearance_m, 6), round(i.wire_proximity_m, 6),
                round(i.dust_index, 6), round(i.label_suitability, 6), round(i.sample_weight, 6),
                i.obstructed, i.is_padding, i.policy_epoch,
            )
            for i in candidates
        )
        raw = json.dumps(
            {"sortie_id": sortie_id, "cutoff_ts_s": cutoff_ts_s, "policy_epoch": policy_epoch, "items": canonical_items},
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def commit_sortie_batch(
        self,
        commit_key: str,
        sortie_id: str,
        cutoff_ts_s: int,
        candidates: Sequence[LandingZoneTelemetry],
        micro_batch_size: int = 4,
        expected_version_id: int | None = None,
        policy_epoch: int | None = None,
    ) -> SortieCommitSummary:
        """Ingest, normalize, gate, fold, accumulate gradients, and atomically commit a wave."""
        active_ver = self._ledger.get_active_version()
        self._sync_gate_epoch(active_ver.policy_epoch)
        snapshot = active_ver.to_snapshot()
        eff_epoch = policy_epoch if policy_epoch is not None else snapshot.policy_epoch
        eff_expected_ver = expected_version_id if expected_version_id is not None else snapshot.version_id

        window = SortieWindowSpec(sortie_id=sortie_id, cutoff_ts_s=cutoff_ts_s, policy_epoch=eff_epoch)
        site_slice = self._ingestor.ingest(candidates, window)
        chunks = self._ingestor.slice_micro_batches(site_slice, max(1, micro_batch_size))
        merged_moments = self._normalizer.merge_states([self._normalizer.summarize_records(c) for c in chunks])

        fold_states, grad_accs, all_holds = [], [], []
        attenuated_total = quarantined_total = 0
        for chunk in chunks:
            normed = self._normalizer.standardize_records(chunk, merged_moments)
            report = self._hazard_gate.evaluate_batch(normed, batch_policy_epoch=eff_epoch)
            attenuated_total += report.attenuated_count
            quarantined_total += report.quarantined_count
            all_holds.extend(report.holds)
            fold_states.append(self._folder.fold_records(report.gated_records, snapshot.weights, snapshot.bias, snapshot.policy_epoch))
            grad_accs.append(self._grad_acc.accumulate_micro_batch(snapshot, report.gated_records))

        merged_fold = self._folder.merge_states(fold_states) if fold_states else self._folder.empty_state(snapshot.policy_epoch)
        merged_grad = self._grad_acc.merge_accumulators(grad_accs) if grad_accs else self._grad_acc.empty_accumulator(snapshot)
        step_result = self._grad_acc.apply_accumulated_step(snapshot, merged_grad)
        payload_digest = self._compute_payload_digest(sortie_id, cutoff_ts_s, eff_epoch, candidates)

        receipt: CommitReceipt = self._ledger.commit_wave(
            commit_key, eff_expected_ver, step_result, merged_fold, all_holds, payload_digest, self._folder
        )
        return SortieCommitSummary(
            receipt.commit_key, sortie_id, receipt.version_id, receipt.policy_epoch, receipt.active_site_count,
            site_slice.masked_count, site_slice.causal_rejected_count, quarantined_total, attenuated_total,
            receipt.idempotent_replay, receipt.state_digest, step_result.effective_lr,
            step_result.was_clipped, self._folder.rank_sites(merged_fold),
        )

    def retract_sites(
        self,
        retract_commit_key: str,
        source_commit_key: str,
        site_ids: Sequence[str],
        expected_version_id: int | None = None,
    ) -> RetractionReceipt:
        """Apply exact late-site retraction to a committed sortie fold state."""
        active = self._ledger.get_active_version()
        exp_ver = expected_version_id if expected_version_id is not None else active.version_id
        return self._ledger.retract_from_commit(retract_commit_key, source_commit_key, exp_ver, site_ids, self._folder)

    def rollback_version(self, target_version_id: int) -> RollbackReceipt:
        """Roll back checkpoint weights and advance the rotor hazard gate policy epoch."""
        receipt = self._ledger.rollback_to_version(target_version_id)
        self._sync_gate_epoch(receipt.new_policy_epoch)
        return receipt

    def get_versions_overview(self, limit: int = 50) -> dict[str, Any]:
        """Return active version, version history, journal mode, and persisted hazard holds."""
        active = self._ledger.get_active_version()
        versions = self._ledger.list_versions(limit=limit)
        return {
            "journal_mode": self._ledger.journal_mode,
            "active_version_id": active.version_id,
            "active_policy_epoch": active.policy_epoch,
            "versions": [
                {
                    "version_id": v.version_id,
                    "policy_epoch": v.policy_epoch,
                    "wave_index": v.wave_index,
                    "weights": [round(w, 6) for w in v.weights],
                    "bias": round(v.bias, 6),
                    "state_digest": v.state_digest,
                    "is_active": v.is_active,
                    "rolled_back_from": v.rolled_back_from,
                }
                for v in versions
            ],
            "hazard_holds": list(self._ledger.list_holds()),
        }

"""End-to-end orchestration pipeline for rescue helicopter landing-zone selection."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Sequence

from heli_pad_selector.airfield_ckpt_wal import (
    AirfieldCheckpointLedger,
    CommitReceipt,
    RetractionReceipt,
    RollbackReceipt,
)
from heli_pad_selector.dispatch_grad_acc import DispatchGradientAccumulator, GradScheduleConfig
from heli_pad_selector.rotor_hazard_gate import (
    HazardGatePolicy,
    HazardHoldRecord,
    RotorHazardGate,
)
from heli_pad_selector.sector_shard_fold import SectorShardFolder, SiteRankingEntry
from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SortieSiteIngestor,
    SortieWindowSpec,
)
from heli_pad_selector.wind_slope_norm import NormalizationConfig, WindSlopeNormalizer

BOARD_STATUS_RELEASED = "released"
BOARD_STATUS_CONFLICT = "conflict_hold"
BOARD_STATUS_QUARANTINED = "quarantined"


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
    conflicted_count: int = 0
    board: tuple[SiteRankingEntry, ...] = ()

    @staticmethod
    def _entry_to_dict(entry: SiteRankingEntry) -> dict[str, Any]:
        return {
            "site_id": entry.site_id,
            "sector_id": entry.sector_id,
            "score": round(entry.score, 6),
            "score_micro": entry.score_micro,
            "weight_micro": entry.weight_micro,
            "risk_score": round(entry.risk_score, 6),
            "canonical_key": entry.canonical_key,
            "policy_epoch": entry.policy_epoch,
            "status": entry.status,
            "released": entry.released,
            "hold_reason": entry.hold_reason,
        }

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
            "conflicted_count": self.conflicted_count,
            "attenuated_count": self.attenuated_count,
            "idempotent_replay": self.idempotent_replay,
            "state_digest": self.state_digest,
            "effective_lr": round(self.effective_lr, 6),
            "was_clipped": self.was_clipped,
            "rankings": [self._entry_to_dict(e) for e in self.rankings],
            "board": [self._entry_to_dict(e) for e in (self.board or self.rankings)],
        }


def _entry_sort_key(entry: SiteRankingEntry) -> tuple[int, str, str, str]:
    return (-entry.score_micro, entry.site_id, entry.sector_id, entry.canonical_key)


def entries_from_dicts(payload: Sequence[dict[str, Any]]) -> tuple[SiteRankingEntry, ...]:
    """Rebuild ranking entries from the persisted wave board JSON."""
    entries: list[SiteRankingEntry] = []
    for item in payload:
        entries.append(
            SiteRankingEntry(
                canonical_key=str(item["canonical_key"]),
                site_id=str(item["site_id"]),
                sector_id=str(item["sector_id"]),
                score_micro=int(item["score_micro"]),
                score=float(item.get("score", int(item["score_micro"]) / 1_000_000_000)),
                weight_micro=int(item.get("weight_micro", 0)),
                risk_score=float(item.get("risk_score", 0.0)),
                policy_epoch=int(item.get("policy_epoch", 1)),
                status=str(item.get("status", BOARD_STATUS_RELEASED)),
                hold_reason=str(item.get("hold_reason", "")),
            )
        )
    return tuple(entries)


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
        # Serialize read-compute-commit waves per pipeline instance so concurrent
        # recon submissions and version switches cannot interleave a wave.
        self._wave_lock = threading.RLock()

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
        """Ingest, normalize, gate, fold, accumulate gradients, and atomically commit a wave.

        Isolated hazard pads stay in the ``hazard_holds`` alarm ledger but are
        excluded from normalization moments, folding, and gradient updates, so the
        board and weights are bit-identical to a wave that never received them.
        Concurrent re-measurements of one physical pad collapse to one seat;
        contradictory reports place the pad on the board with a conflict hold but
        never release it for selection until a resolving wave is committed.
        """
        with self._wave_lock:
            active_ver = self._ledger.get_active_version()
            self._sync_gate_epoch(active_ver.policy_epoch)
            snapshot = active_ver.to_snapshot()
            eff_epoch = policy_epoch if policy_epoch is not None else snapshot.policy_epoch
            eff_expected_ver = expected_version_id if expected_version_id is not None else snapshot.version_id
            payload_digest = self._compute_payload_digest(
                sortie_id, cutoff_ts_s, eff_epoch, candidates
            )

            # Idempotent resume: an already committed key with the same payload
            # returns the exact persisted board, even after a version switch and
            # epoch bump, so an interrupted wave can be retried and converge to
            # the same ranking/weights as the uninterrupted chunked run.
            existing_commit = self._ledger.get_commit(commit_key)
            if existing_commit is not None and existing_commit["payload_digest"] == payload_digest:
                return self._build_resume_summary(commit_key, sortie_id, existing_commit)

            window = SortieWindowSpec(sortie_id=sortie_id, cutoff_ts_s=cutoff_ts_s, policy_epoch=eff_epoch)
            site_slice = self._ingestor.ingest(candidates, window)
            chunks = self._ingestor.slice_micro_batches(site_slice, max(1, micro_batch_size))
            records_by_key = {rec.canonical_key: rec for rec in site_slice.records}

            conflict_holds, conflict_keys, conflict_verdicts = self._detect_conflict_pads(
                site_slice, eff_epoch
            )

            (
                terminal_reports,
                final_moments,
                excluded_keys,
                gate_holds,
                attenuated_total,
            ) = self._isolate_hazard_cohort(chunks, conflict_keys, eff_epoch)

            fold_states, grad_accs = [], []
            for report in terminal_reports:
                fold_states.append(
                    self._folder.fold_records(
                        report.gated_records, snapshot.weights, snapshot.bias, snapshot.policy_epoch
                    )
                )
                grad_accs.append(self._grad_acc.accumulate_micro_batch(snapshot, report.gated_records))
            # Reports are only needed to feed folding/grad accumulation; release the
            # per-record gated objects before the SQLite/JSON commit peak.
            del terminal_reports

            merged_fold = (
                self._folder.merge_states(fold_states)
                if fold_states
                else self._folder.empty_state(snapshot.policy_epoch)
            )
            merged_grad = (
                self._grad_acc.merge_accumulators(grad_accs)
                if grad_accs
                else self._grad_acc.empty_accumulator(snapshot)
            )
            step_result = self._grad_acc.apply_accumulated_step(snapshot, merged_grad)

            board_entries = self._build_board(
                site_slice=site_slice,
                records_by_key=records_by_key,
                released_entries=tuple(self._folder.rank_sites(merged_fold)),
                excluded_keys=excluded_keys,
                conflict_keys=conflict_keys,
                conflict_verdicts=conflict_verdicts,
                final_moments=final_moments,
                snapshot=snapshot,
                eff_epoch=eff_epoch,
            )
            # Primary rankings = released pads plus unresolved conflict holds;
            # definitively quarantined pads stay only in the full board/ledger.
            primary_rankings = tuple(e for e in board_entries if e.status != BOARD_STATUS_QUARANTINED)

            wave_meta = {
                "counts": {
                    "masked_count": site_slice.masked_count,
                    "causal_rejected_count": site_slice.causal_rejected_count,
                    "quarantined_count": len(gate_holds),
                    "conflicted_count": len(conflict_holds),
                    "attenuated_count": attenuated_total,
                    "active_site_count": merged_fold.active_count,
                },
                "board": [SortieCommitSummary._entry_to_dict(e) for e in board_entries],
            }
            all_holds: list[HazardHoldRecord] = [*conflict_holds, *gate_holds]
            receipt: CommitReceipt = self._ledger.commit_wave(
                commit_key,
                eff_expected_ver,
                step_result,
                merged_fold,
                all_holds,
                payload_digest,
                self._folder,
                wave_meta=wave_meta,
            )
            return SortieCommitSummary(
                receipt.commit_key,
                sortie_id,
                receipt.version_id,
                receipt.policy_epoch,
                receipt.active_site_count,
                site_slice.masked_count,
                site_slice.causal_rejected_count,
                len(gate_holds),
                attenuated_total,
                receipt.idempotent_replay,
                receipt.state_digest,
                step_result.effective_lr,
                step_result.was_clipped,
                primary_rankings,
                conflicted_count=len(conflict_holds),
                board=board_entries,
            )

    def _detect_conflict_pads(
        self, site_slice: Any, eff_epoch: int
    ) -> tuple[list[HazardHoldRecord], set[str], dict[str, Any]]:
        """Find same-pad report groups whose safety readings contradict."""
        holds: list[HazardHoldRecord] = []
        keys: set[str] = set()
        verdicts: dict[str, Any] = {}
        for recon in site_slice.reconciliations:
            verdict = self._hazard_gate.detect_pad_conflict(
                recon.site_id, recon.sector_id, recon.facts, policy_epoch=eff_epoch
            )
            if not verdict.is_conflict:
                continue
            keys.add(recon.representative_key)
            verdicts[recon.representative_key] = verdict
            holds.append(
                HazardHoldRecord(
                    recon.site_id,
                    recon.sector_id,
                    verdict.hold_reason,
                    verdict.risk_score,
                    eff_epoch,
                    verdict.latest_captured_at_s,
                )
            )
        return holds, keys, verdicts

    def _isolate_hazard_cohort(
        self,
        chunks: Sequence[Sequence[Any]],
        initial_excluded: set[str],
        eff_epoch: int,
    ) -> tuple[list[Any], Any, set[str], list[HazardHoldRecord], int]:
        """Fixed-point gate/moment pass that removes every hazard-isolated pad.

        Moments are re-anchored over the surviving cohort after each removal
        round, so released sites are standardized exactly as if the isolated
        pads had never been received.  Each round is linear; removal shrinks the
        cohort and the process terminates at a gate pass with no new holds.
        """
        excluded = set(initial_excluded)
        gate_holds: list[HazardHoldRecord] = []
        terminal_reports: list[Any] = []
        final_moments = self._normalizer.merge_states([])
        attenuated_total = 0

        if not chunks:
            return terminal_reports, final_moments, excluded, gate_holds, attenuated_total

        max_rounds = sum(len(chunk) for chunk in chunks) + len(excluded) + 2
        for _round in range(max_rounds):
            if excluded:
                cohort_chunks = [
                    tuple(rec for rec in chunk if rec.active_mask == 0 or rec.canonical_key not in excluded)
                    for chunk in chunks
                ]
            else:
                # Common clean-wave path: no pad is isolated, reuse canonical chunks.
                cohort_chunks = list(chunks)
            final_moments = self._normalizer.merge_states(
                [self._normalizer.summarize_records(chunk) for chunk in cohort_chunks]
            )
            round_reports: list[Any] = []
            new_keys: set[str] = set()
            for chunk in cohort_chunks:
                normed = self._normalizer.standardize_records(chunk, final_moments)
                report = self._hazard_gate.evaluate_batch(normed, batch_policy_epoch=eff_epoch)
                round_reports.append(report)
                gate_holds.extend(report.holds)
                for gated in report.gated_records:
                    if gated.quarantined and gated.canonical_key not in excluded:
                        new_keys.add(gated.canonical_key)

            if not new_keys:
                terminal_reports = round_reports
                attenuated_total = sum(report.attenuated_count for report in round_reports)
                return terminal_reports, final_moments, excluded, gate_holds, attenuated_total

            excluded.update(new_keys)

        raise RuntimeError("Hazard isolation fixed point did not converge")

    def _build_board(
        self,
        *,
        site_slice: Any,
        records_by_key: dict[str, Any],
        released_entries: tuple[SiteRankingEntry, ...],
        excluded_keys: set[str],
        conflict_keys: set[str],
        conflict_verdicts: dict[str, Any],
        final_moments: Any,
        snapshot: Any,
        eff_epoch: int,
    ) -> tuple[SiteRankingEntry, ...]:
        """Assemble the deterministic full console board (all pads, score order).

        Entries carry ``status``: ``released`` pads drive the fold/weights,
        ``conflict_hold`` pads are visible but not cleared, and ``quarantined``
        pads are isolated hazards retained in the alarm ledger/audit view.
        """
        blocked_keys = [key for key in excluded_keys if key in records_by_key]
        display_by_key: dict[str, Any] = {}
        if blocked_keys:
            incident_records = [records_by_key[key] for key in blocked_keys]
            incident_normed = self._normalizer.standardize_records(incident_records, final_moments)
            incident_report = self._hazard_gate.evaluate_batch(
                incident_normed, batch_policy_epoch=eff_epoch
            )
            display_by_key = {gated.canonical_key: gated for gated in incident_report.gated_records}

        blocked_entries: list[SiteRankingEntry] = []
        for key in blocked_keys:
            rec = records_by_key[key]
            gated = display_by_key.get(key)
            if gated is not None:
                score_micro, _weight_micro, _feats = self._folder.score_record_micro(
                    gated, snapshot.weights, snapshot.bias
                )
                risk_score = gated.risk_score
                epoch = gated.policy_epoch
            else:
                score_micro = 0
                risk_score = 0.0
                epoch = snapshot.policy_epoch
            if key in conflict_keys:
                verdict = conflict_verdicts.get(key)
                reason = verdict.hold_reason if verdict is not None else "conflicting_remeasurements"
                status = BOARD_STATUS_CONFLICT
            else:
                reason = gated.hold_reason if gated is not None and gated.hold_reason else "hazard_quarantine"
                status = BOARD_STATUS_QUARANTINED
            blocked_entries.append(
                SiteRankingEntry(
                    key, rec.site_id, rec.sector_id, score_micro, score_micro / 1_000_000_000,
                    0, risk_score, epoch, status, reason,
                )
            )

        return tuple(sorted([*released_entries, *blocked_entries], key=_entry_sort_key))

    def _build_resume_summary(
        self, commit_key: str, sortie_id: str, row: dict[str, Any]
    ) -> SortieCommitSummary:
        """Reconstruct the exact committed summary for an idempotent resume/replay."""
        grad_payload: dict[str, Any] = {}
        try:
            grad_payload = json.loads(row.get("grad_micro_json") or "{}")
        except (json.JSONDecodeError, TypeError):
            grad_payload = {}
        meta = grad_payload.get("wave_meta") or {}
        counts = meta.get("counts") or {}
        board = entries_from_dicts(meta.get("board") or ())
        if not board:
            fold_state = self._folder.deserialize_state(json.loads(row["fold_state_json"]))
            board = self._folder.rank_sites(fold_state)
        rankings = tuple(e for e in board if e.status != BOARD_STATUS_QUARANTINED)
        version = self._ledger.get_version_record(int(row["version_id"]))
        state_digest = version.state_digest if version is not None else str(row.get("version_id"))
        return SortieCommitSummary(
            commit_key=commit_key,
            sortie_id=sortie_id,
            version_id=int(row["version_id"]),
            policy_epoch=int(row["policy_epoch"]),
            active_site_count=int(row["active_site_count"]),
            masked_count=int(counts.get("masked_count", 0)),
            causal_rejected_count=int(counts.get("causal_rejected_count", 0)),
            quarantined_count=int(counts.get("quarantined_count", 0)),
            attenuated_count=int(counts.get("attenuated_count", 0)),
            idempotent_replay=True,
            state_digest=state_digest,
            effective_lr=float(grad_payload.get("effective_lr", 0.0)),
            was_clipped=bool(grad_payload.get("was_clipped", False)),
            rankings=rankings,
            conflicted_count=int(counts.get("conflicted_count", 0)),
            board=board,
        )

    def retract_sites(
        self,
        retract_commit_key: str,
        source_commit_key: str,
        site_ids: Sequence[str],
        expected_version_id: int | None = None,
    ) -> RetractionReceipt:
        """Apply exact late-site retraction to a committed sortie fold state."""
        with self._wave_lock:
            active = self._ledger.get_active_version()
            exp_ver = expected_version_id if expected_version_id is not None else active.version_id
            return self._ledger.retract_from_commit(
                retract_commit_key, source_commit_key, exp_ver, site_ids, self._folder
            )

    def rollback_version(self, target_version_id: int) -> RollbackReceipt:
        """Roll back checkpoint weights and advance the rotor hazard gate policy epoch."""
        with self._wave_lock:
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

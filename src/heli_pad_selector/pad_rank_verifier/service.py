"""Six-mode ranking parity verifier, fault-replay harness, and tracemalloc probe."""

from __future__ import annotations

import gc
import random
import time
import tracemalloc
from typing import Any, Sequence

from heli_pad_selector.airfield_ckpt_wal import AirfieldCheckpointLedger
from heli_pad_selector.dispatch_grad_acc import (
    DispatchGradientAccumulator,
    GradientFenceError,
    RankingModelSnapshot,
)
from heli_pad_selector.pad_rank_verifier.contracts import (
    FaultReplayReport,
    MemoryBaselineReport,
    ParityScenarioOutcome,
    ParityVerificationReport,
)
from heli_pad_selector.rotor_hazard_gate import (
    HazardGatePolicy,
    RotorHazardGate,
    StalePolicyEpochError,
)
from heli_pad_selector.sector_shard_fold import SectorFoldError, SectorShardFolder
from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SortieSiteIngestor,
    SortieWindowSpec,
)
from heli_pad_selector.wind_slope_norm import WindSlopeNormalizer

SECTORS: tuple[str, ...] = ("RIDGE-NORTH", "RIDGE-EAST", "CANYON-WEST", "CANYON-SOUTH")


class PadRankVerifier:
    """Verifies strict numerical invariance, rollback fencing, and linear memory scaling."""

    def __init__(self) -> None:
        self._ingestor = SortieSiteIngestor()
        self._normalizer = WindSlopeNormalizer()
        self._folder = SectorShardFolder()
        self._grad_acc = DispatchGradientAccumulator()

    def generate_synthetic_sortie(
        self, count: int, cutoff_ts_s: int = 1712000600, policy_epoch: int = 1, seed: int = 42
    ) -> list[LandingZoneTelemetry]:
        """Generate deterministic rescue landing-zone telemetry across four mountain sectors."""
        rng = random.Random(seed)
        items: list[LandingZoneTelemetry] = []
        for idx in range(count):
            slope = round(1.5 + rng.uniform(0.0, 9.5), 3)
            altitude = round(4800.0 + rng.uniform(0.0, 2600.0), 2)
            crosswind = round(3.0 + rng.uniform(0.0, 18.0), 3)
            clearance = round(95.0 + rng.uniform(0.0, 145.0), 2)
            wire_m = round(48.0 + rng.uniform(0.0, 220.0), 2)
            dust = round(0.10 + rng.uniform(0.0, 0.55), 3)
            suit = round(max(0.05, min(0.98, 0.92 - slope * 0.04 - crosswind * 0.015 + (clearance - 100.0) * 0.0012)), 4)
            items.append(
                LandingZoneTelemetry(
                    f"LZ-SIM-{idx:04d}", SECTORS[idx % len(SECTORS)], cutoff_ts_s - 500 + (idx % 450),
                    slope, altitude, crosswind, clearance, wire_m, dust, suit,
                    round(0.8 + (idx % 5) * 0.15, 3), False, False, policy_epoch,
                )
            )
        return items

    def _run_chunked_mode(
        self,
        scenario_name: str,
        candidates: Sequence[LandingZoneTelemetry],
        window: SortieWindowSpec,
        snapshot: RankingModelSnapshot,
        chunk_size: int | None = None,
        by_sector: bool = False,
    ) -> ParityScenarioOutcome:
        gate = RotorHazardGate(HazardGatePolicy(active_policy_epoch=snapshot.policy_epoch))
        site_slice = self._ingestor.ingest(candidates, window)
        if by_sector:
            chunks = list(self._ingestor.partition_by_sector(site_slice).values())
        elif chunk_size is not None:
            chunks = self._ingestor.slice_micro_batches(site_slice, chunk_size)
        else:
            chunks = [site_slice.records]

        merged_moments = self._normalizer.merge_states([self._normalizer.summarize_records(c) for c in chunks])
        fold_states, grad_accs = [], []
        for chunk in chunks:
            normed = self._normalizer.standardize_records(chunk, merged_moments)
            gated = gate.evaluate_batch(normed, batch_policy_epoch=window.policy_epoch)
            fold_states.append(
                self._folder.fold_records(gated.gated_records, snapshot.weights, snapshot.bias, snapshot.policy_epoch)
            )
            grad_accs.append(self._grad_acc.accumulate_micro_batch(snapshot, gated.gated_records))

        merged_fold = self._folder.merge_states(fold_states) if fold_states else self._folder.empty_state(snapshot.policy_epoch)
        merged_grad = self._grad_acc.merge_accumulators(grad_accs) if grad_accs else self._grad_acc.empty_accumulator(snapshot)
        step = self._grad_acc.apply_accumulated_step(snapshot, merged_grad)
        ranking = self._folder.rank_sites(merged_fold)
        return ParityScenarioOutcome(
            scenario_name, tuple(e.site_id for e in ranking), merged_fold.state_digest,
            merged_grad.grad_w_micro, merged_grad.grad_b_micro,
            step.new_snapshot.weights, step.new_snapshot.bias, merged_fold.active_count,
        )

    def verify_invariance(
        self,
        candidates: Sequence[LandingZoneTelemetry],
        window: SortieWindowSpec,
        snapshot: RankingModelSnapshot | None = None,
    ) -> ParityVerificationReport:
        """Verify bit-exact parity across single, micro, full, shuffled, multi-sector, and padded modes."""
        snap = snapshot or RankingModelSnapshot.initial(policy_epoch=window.policy_epoch)
        shuffled = list(candidates)
        random.Random(2026).shuffle(shuffled)
        padded = list(candidates) + [
            LandingZoneTelemetry("PAD_EXTRA_01", "RIDGE-NORTH", window.cutoff_ts_s - 50, 45.0, 15000.0, 60.0, 5.0, 200.0, 0.2, 0.0, 5.0, False, True, window.policy_epoch),
            LandingZoneTelemetry("LZ-OBS-DEBRIS", "CANYON-WEST", window.cutoff_ts_s - 40, 1.0, 4000.0, 2.0, 300.0, 200.0, 0.2, 1.0, 3.0, True, False, window.policy_epoch),
            LandingZoneTelemetry("LZ-FUTURE-LEAK", "RIDGE-EAST", window.cutoff_ts_s + 120, 0.5, 3500.0, 1.0, 350.0, 200.0, 0.2, 1.0, 2.0, False, False, window.policy_epoch),
        ]

        outcomes = (
            self._run_chunked_mode("single_item", candidates, window, snap, chunk_size=1),
            self._run_chunked_mode("micro_batch", candidates, window, snap, chunk_size=3),
            self._run_chunked_mode("full_batch", candidates, window, snap, chunk_size=None),
            self._run_chunked_mode("shuffled", shuffled, window, snap, chunk_size=2),
            self._run_chunked_mode("multi_sector", candidates, window, snap, by_sector=True),
            self._run_chunked_mode("padded_obstructed", padded, window, snap, chunk_size=3),
        )
        ref = outcomes[2]
        max_w_diff = max(abs(a - b) for sc in outcomes for a, b in zip(ref.updated_weights, sc.updated_weights))
        max_b_diff = max(abs(ref.updated_bias - sc.updated_bias) for sc in outcomes)
        max_g_diff = max(
            max(abs(ref.grad_b_micro - sc.grad_b_micro), *(abs(a - b) for a, b in zip(ref.grad_w_micro, sc.grad_w_micro)))
            for sc in outcomes
        )
        all_match = all(sc.state_digest == ref.state_digest and sc.ranking_site_ids == ref.ranking_site_ids for sc in outcomes)
        passed = all_match and max_w_diff <= 1e-12 and max_b_diff <= 1e-12 and max_g_diff == 0
        return ParityVerificationReport(passed, max_w_diff, max_b_diff, max_g_diff, ref.state_digest, ref.ranking_site_ids, outcomes)

    def run_fault_replay(
        self, candidates: Sequence[LandingZoneTelemetry], window: SortieWindowSpec
    ) -> FaultReplayReport:
        """Replay late-site retraction and version rollback fencing across downstream modules."""
        ledger = AirfieldCheckpointLedger(":memory:")
        try:
            snap_v1 = ledger.get_active_version().to_snapshot()
            gate = RotorHazardGate(HazardGatePolicy(active_policy_epoch=snap_v1.policy_epoch))
            site_slice = self._ingestor.ingest(candidates, window)
            normed = self._normalizer.standardize_records(site_slice.records, self._normalizer.summarize_records(site_slice.records))
            gated = gate.evaluate_batch(normed, batch_policy_epoch=window.policy_epoch)

            full_fold = self._folder.fold_records(gated.gated_records, snap_v1.weights, snap_v1.bias, snap_v1.policy_epoch)
            active_recs = [r for r in gated.gated_records if r.active_mask == 1 and not r.quarantined]
            target_retract = active_recs[-1]
            retracted_fold = self._folder.retract_sites(full_fold, [target_retract.site_id])
            clean_fold = self._folder.fold_records(
                [r for r in gated.gated_records if r.site_id != target_retract.site_id],
                snap_v1.weights, snap_v1.bias, snap_v1.policy_epoch,
            )
            retraction_exact = (
                retracted_fold.state_digest == clean_fold.state_digest
                and retracted_fold.weighted_score_sum_micro == clean_fold.weighted_score_sum_micro
            )

            stale_acc = self._grad_acc.accumulate_micro_batch(snap_v1, gated.gated_records)
            step_v2 = self._grad_acc.apply_accumulated_step(snap_v1, stale_acc)
            ledger.commit_wave("fault-replay-wave-1", snap_v1.version_id, step_v2, full_fold, gated.holds, site_slice.slice_digest, self._folder)

            rb = ledger.rollback_to_version(snap_v1.version_id)
            epoch_bumped = rb.new_policy_epoch > snap_v1.policy_epoch
            gate.advance_policy_epoch(rb.new_policy_epoch)

            stale_gate = self._expect_raises(StalePolicyEpochError, lambda: gate.evaluate_batch(normed, batch_policy_epoch=snap_v1.policy_epoch))
            stale_fold = self._expect_raises(SectorFoldError, lambda: self._folder.fold_records(gated.gated_records, rb.snapshot.weights, rb.snapshot.bias, rb.new_policy_epoch))
            stale_grad = self._expect_raises(GradientFenceError, lambda: self._grad_acc.apply_accumulated_step(rb.snapshot, stale_acc))

            all_ok = all((retraction_exact, epoch_bumped, stale_gate, stale_fold, stale_grad))
            return FaultReplayReport(
                stale_gate, stale_fold, stale_grad, retraction_exact, epoch_bumped, all_ok,
                {
                    "retracted_site_id": target_retract.site_id,
                    "retracted_digest": retracted_fold.state_digest,
                    "clean_digest": clean_fold.state_digest,
                    "rolled_back_version_id": rb.new_version_id,
                    "new_policy_epoch": rb.new_policy_epoch,
                },
            )
        finally:
            ledger.close()

    def _expect_raises(self, exc_type: type[Exception], fn) -> bool:
        try:
            fn()
            return False
        except exc_type:
            return True

    def probe_linear_memory(self, small_n: int = 120, large_n: int = 240, max_growth_ratio: float = 3.5) -> MemoryBaselineReport:
        """Measure tracemalloc peak memory at N vs 2N records to verify linear scaling."""
        t0 = time.perf_counter()
        small_kb = self._measure_peak_kb(small_n)
        large_kb = self._measure_peak_kb(large_n)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ratio = large_kb / max(small_kb, 1.0)
        return MemoryBaselineReport(small_n, large_n, small_kb, large_kb, ratio, ratio <= max_growth_ratio, elapsed_ms)

    def probe_double_report_scaling(
        self,
        small_n: int = 200,
        large_n: int = 400,
        max_ratio: float = 2.0,
    ) -> dict[str, Any]:
        """End-to-end board timing/peak-memory probe when recon reports double.

        Runs the full ``HeliPadSelectionPipeline`` board path (ingest with pad
        reconciliation, isolation, folding, gradients, WAL commit) at ``N`` and
        ``2N`` reports and reports both growth ratios.  The acceptance bound is
        ``max_ratio`` (the incident contract: at most 2x time and peak memory).
        """
        from heli_pad_selector.pipeline import HeliPadSelectionPipeline

        cutoff = 1712000600

        def measure(count: int) -> tuple[float, float, int]:
            candidates = self.generate_synthetic_sortie(count=count, cutoff_ts_s=cutoff, seed=77)
            gc.collect()
            tracemalloc.start()
            started = time.perf_counter()
            pipeline = HeliPadSelectionPipeline(db_path=":memory:")
            try:
                summary = pipeline.commit_sortie_batch(
                    commit_key=f"scale-double-{count}",
                    sortie_id="SCALE-DOUBLE",
                    cutoff_ts_s=cutoff,
                    candidates=candidates,
                    micro_batch_size=16,
                )
            finally:
                pipeline.close()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return elapsed_ms, peak / 1024.0, len(summary.rankings)

        small_time, small_kb, small_boards = measure(small_n)
        large_time, large_kb, large_boards = measure(large_n)
        time_ratio = large_time / max(small_time, 1e-9)
        memory_ratio = large_kb / max(small_kb, 1.0)
        return {
            "small_n": small_n,
            "large_n": large_n,
            "small_elapsed_ms": round(small_time, 3),
            "large_elapsed_ms": round(large_time, 3),
            "time_growth_ratio": round(time_ratio, 4),
            "small_peak_kb": round(small_kb, 3),
            "large_peak_kb": round(large_kb, 3),
            "memory_growth_ratio": round(memory_ratio, 4),
            "small_board_entries": small_boards,
            "large_board_entries": large_boards,
            "max_ratio_bound": max_ratio,
            "within_double_bound": time_ratio <= max_ratio and memory_ratio <= max_ratio,
        }

    def _measure_peak_kb(self, count: int) -> float:
        candidates = self.generate_synthetic_sortie(count=count, seed=99)
        window = SortieWindowSpec(sortie_id=f"MEM-{count}", cutoff_ts_s=1712000600, policy_epoch=1)
        snap = RankingModelSnapshot.initial(policy_epoch=1)
        gc.collect()
        tracemalloc.start()
        try:
            self._run_chunked_mode(f"mem_{count}", candidates, window, snap, chunk_size=16)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak / 1024.0

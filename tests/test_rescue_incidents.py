"""Regression tests for the rescue console incident contract (task solo-2611).

Covers the seven guarantees from the field report:

1. A near-high-voltage pad is isolated into the alarm ledger, but the board and
   selection weights stay bit-identical to a wave that never received it.
2. Concurrent re-measurements of one physical helipad occupy exactly one seat.
3. Contradictory re-measurements still surface the usable pad on the board, but
   a conflict hold blocks release until a resolving report arrives.
4. Chunked and whole-batch boards/weights are identical.
5. Replaying/resuming a committed wave after a version switch returns the same
   board; concurrent identical-key submissions commit once.
6. Doubling recon reports keeps time-to-board and peak memory within ~2x.
"""

from __future__ import annotations

import io
import json
import os
import random
import tempfile
import threading
import unittest
from contextlib import redirect_stdout

from heli_pad_selector.cli import main as cli_main
from heli_pad_selector.http_api import HeliPadHttpRouter
from heli_pad_selector.pad_rank_verifier import PadRankVerifier
from heli_pad_selector.pipeline import HeliPadSelectionPipeline
from heli_pad_selector.sortie_site_in import (
    LandingZoneTelemetry,
    SortieSiteIngestor,
    SortieWindowSpec,
)

CUTOFF = 1712000600


def make_site(
    site_id: str,
    sector_id: str = "RIDGE-NORTH",
    captured_at_s: int = 1712000100,
    **kwargs,
) -> LandingZoneTelemetry:
    params = {
        "site_id": site_id,
        "sector_id": sector_id,
        "captured_at_s": captured_at_s,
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


def safe_pair() -> list[LandingZoneTelemetry]:
    return [
        make_site("LZ-SAFE-1", captured_at_s=1712000100),
        make_site(
            "LZ-SAFE-2",
            sector_id="CANYON-WEST",
            captured_at_s=1712000110,
            slope_deg=5.0,
            crosswind_kt=12.0,
        ),
    ]


def hv_pad() -> LandingZoneTelemetry:
    return make_site(
        "LZ-HV-PAD",
        captured_at_s=1712000120,
        slope_deg=11.2,
        density_alt_ft=7120.0,
        crosswind_kt=23.4,
        approach_clearance_m=78.0,
        wire_proximity_m=12.0,
        dust_index=0.9,
        label_suitability=0.2,
    )


def board_signature(summary) -> list[tuple]:
    return [
        (e.site_id, e.sector_id, e.status, e.score_micro, e.weight_micro, e.hold_reason)
        for e in summary.board
    ]


def ranking_signature(summary) -> list[tuple]:
    return [(e.site_id, e.status, e.score_micro, e.weight_micro) for e in summary.rankings]


class TestQuarantineIsolationParity(unittest.TestCase):
    def test_isolated_hv_pad_kept_in_ledger_but_board_weights_match_absent(self) -> None:
        clean_pipeline = HeliPadSelectionPipeline(":memory:")
        with_pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            clean = clean_pipeline.commit_sortie_batch(
                "incident-clean", "SORTIE-INC", CUTOFF, safe_pair(), micro_batch_size=2
            )
            with_hv = with_pipeline.commit_sortie_batch(
                "incident-with-hv", "SORTIE-INC", CUTOFF, safe_pair() + [hv_pad()],
                micro_batch_size=2,
            )

            clean_rank = [
                (e.site_id, e.score_micro, e.weight_micro, e.risk_score) for e in clean.rankings
            ]
            hv_rank = [
                (e.site_id, e.score_micro, e.weight_micro, e.risk_score) for e in with_hv.rankings
            ]
            self.assertEqual(clean_rank, hv_rank)
            self.assertEqual([e.site_id for e in clean.rankings], ["LZ-SAFE-1", "LZ-SAFE-2"])
            self.assertNotIn("LZ-HV-PAD", [e.site_id for e in with_hv.rankings])

            clean_weights = clean_pipeline.ledger.get_active_version().weights
            hv_weights = with_pipeline.ledger.get_active_version().weights
            self.assertEqual(clean_weights, hv_weights)
            self.assertEqual(
                clean_pipeline.ledger.get_active_version().bias,
                with_pipeline.ledger.get_active_version().bias,
            )
            self.assertEqual(clean.state_digest, with_hv.state_digest)

            self.assertEqual(clean.active_site_count, with_hv.active_site_count)
            self.assertEqual(with_hv.active_site_count, 2)
            self.assertEqual(with_hv.quarantined_count, 1)
            self.assertEqual(with_hv.conflicted_count, 0)

            holds = with_pipeline.ledger.list_holds()
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0]["site_id"], "LZ-HV-PAD")
            self.assertIn("wire_strike_clearance", holds[0]["reason"])
            self.assertGreater(holds[0]["risk_score"], 0.5)

            hv_board = {e.site_id: e for e in with_hv.board}
            self.assertIn("LZ-HV-PAD", hv_board)
            self.assertEqual(hv_board["LZ-HV-PAD"].status, "quarantined")
            self.assertFalse(hv_board["LZ-HV-PAD"].released)
            self.assertEqual({e.site_id for e in clean.board}, {"LZ-SAFE-1", "LZ-SAFE-2"})
        finally:
            clean_pipeline.close()
            with_pipeline.close()

    def test_http_commit_receipt_and_versions_carry_hold_with_parity(self) -> None:
        clean_pipeline = HeliPadSelectionPipeline(":memory:")
        hv_pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            clean_router = HeliPadHttpRouter(clean_pipeline)
            hv_router = HeliPadHttpRouter(hv_pipeline)

            def body(key: str, candidates: list[dict]) -> dict:
                return {
                    "commit_key": key,
                    "sortie_id": "HTTP-INC",
                    "cutoff_ts_s": CUTOFF,
                    "policy_epoch": 1,
                    "micro_batch_size": 2,
                    "candidates": candidates,
                }

            safe_dicts = [
                {
                    "site_id": "LZ-API-SAFE-1", "sector_id": "RIDGE-NORTH",
                    "captured_at_s": 1712000100, "slope_deg": 3.2, "density_alt_ft": 6100.0,
                    "crosswind_kt": 7.4, "approach_clearance_m": 195.0, "wire_proximity_m": 220.0,
                    "dust_index": 0.15, "label_suitability": 0.9, "sample_weight": 1.1,
                },
                {
                    "site_id": "LZ-API-SAFE-2", "sector_id": "CANYON-WEST",
                    "captured_at_s": 1712000200, "slope_deg": 5.5, "density_alt_ft": 6350.0,
                    "crosswind_kt": 12.1, "approach_clearance_m": 145.0, "wire_proximity_m": 150.0,
                    "dust_index": 0.3, "label_suitability": 0.71, "sample_weight": 1.0,
                },
            ]
            hv_dict = {
                "site_id": "LZ-API-HV", "sector_id": "CANYON-WEST",
                "captured_at_s": 1712000250, "slope_deg": 9.8, "density_alt_ft": 6800.0,
                "crosswind_kt": 22.0, "approach_clearance_m": 80.0, "wire_proximity_m": 15.0,
                "dust_index": 0.92, "label_suitability": 0.15, "sample_weight": 1.0,
            }

            st_clean, resp_clean = clean_router.dispatch("POST", "/api/v1/helipad/commit", body("http-clean", safe_dicts))
            st_hv, resp_hv = hv_router.dispatch(
                "POST", "/api/v1/helipad/commit", body("http-hv", safe_dicts + [hv_dict])
            )
            self.assertEqual(st_clean, 200)
            self.assertEqual(st_hv, 200)
            self.assertEqual(
                [(r["site_id"], r["score_micro"]) for r in resp_clean["rankings"]],
                [(r["site_id"], r["score_micro"]) for r in resp_hv["rankings"]],
            )
            self.assertEqual(resp_hv["active_site_count"], 2)
            self.assertEqual(resp_hv["quarantined_count"], 1)

            st_v, versions = hv_router.dispatch("GET", "/api/v1/helipad/versions?limit=20")
            self.assertEqual(st_v, 200)
            holds = [h for h in versions["hazard_holds"] if h["site_id"] == "LZ-API-HV"]
            self.assertEqual(len(holds), 1)
            self.assertIn("wire_strike_clearance", holds[0]["reason"])
        finally:
            clean_pipeline.close()
            hv_pipeline.close()


class TestSamePadSingleSeat(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = SortieSiteIngestor()
        self.window = SortieWindowSpec(sortie_id="PAD-DEDUP", cutoff_ts_s=CUTOFF, policy_epoch=1)
        self.duplicate_batch = [
            make_site(
                "LZ-DUP",
                captured_at_s=1712000100,
                slope_deg=3.4,
                wire_proximity_m=180.0,
                label_suitability=0.82,
            ),
            make_site(
                "LZ-DUP",
                captured_at_s=1712000105,
                slope_deg=3.6,
                wire_proximity_m=175.0,
                label_suitability=0.79,
            ),
            make_site("LZ-OTHER", sector_id="CANYON-WEST", captured_at_s=1712000110),
        ]

    def test_ingestor_reconciles_same_pad_to_one_record(self) -> None:
        sliced = self.ingestor.ingest(self.duplicate_batch, self.window)
        self.assertEqual(sliced.pad_count, 2)
        self.assertEqual(len(sliced.records), 2)
        self.assertEqual(sliced.active_count, 2)
        dup_recon = next(r for r in sliced.reconciliations if r.site_id == "LZ-DUP")
        self.assertEqual(dup_recon.report_count, 2)
        self.assertEqual(dup_recon.status, "remeasured")
        representative = next(r for r in sliced.records if r.site_id == "LZ-DUP")
        self.assertEqual(representative.captured_at_s, 1712000105)
        self.assertEqual(dup_recon.representative_key, representative.canonical_key)
        self.assertEqual(len(dup_recon.facts), 2)

    def test_one_seat_across_chunk_sizes_and_orderings(self) -> None:
        signatures: dict[int, list] = {}
        digests: set[str] = set()
        weights: set[tuple[float, ...]] = set()
        for micro_batch in (1, 2, 3, 99):
            pipeline = HeliPadSelectionPipeline(":memory:")
            try:
                summary = pipeline.commit_sortie_batch(
                    f"dedup-mbs-{micro_batch}", "PAD-DEDUP", CUTOFF,
                    self.duplicate_batch, micro_batch_size=micro_batch,
                )
                dup_entries = [e for e in summary.rankings if e.site_id == "LZ-DUP"]
                self.assertEqual(len(dup_entries), 1)
                self.assertEqual(summary.active_site_count, 2)
                site_ids = [e.site_id for e in summary.rankings]
                self.assertEqual(len(site_ids), len(set(site_ids)))
                signatures[micro_batch] = ranking_signature(summary)
                digests.add(summary.state_digest)
                weights.add(pipeline.ledger.get_active_version().weights)
            finally:
                pipeline.close()

        reference = signatures[2]
        for micro_batch, signature in signatures.items():
            self.assertEqual(signature, reference, f"chunk size {micro_batch} diverged")
        self.assertEqual(len(digests), 1)
        self.assertEqual(len(weights), 1)

        rng = random.Random(2026)
        shuffled = list(self.duplicate_batch)
        rng.shuffle(shuffled)
        pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            shuffled_summary = pipeline.commit_sortie_batch(
                "dedup-shuffled", "PAD-DEDUP", CUTOFF, shuffled, micro_batch_size=2
            )
            self.assertEqual(ranking_signature(shuffled_summary), reference)
        finally:
            pipeline.close()


class TestContradictoryRemeasurements(unittest.TestCase):
    def conflict_batch(self) -> list[LandingZoneTelemetry]:
        return [
            make_site(
                "LZ-CONF", captured_at_s=1712000200,
                wire_proximity_m=200.0, slope_deg=3.2, label_suitability=0.88,
            ),
            make_site(
                "LZ-CONF", captured_at_s=1712000205,
                wire_proximity_m=10.0, dust_index=0.9, slope_deg=10.0,
                crosswind_kt=22.0, approach_clearance_m=80.0, label_suitability=0.2,
            ),
            make_site("LZ-OK-1", captured_at_s=1712000210),
            make_site(
                "LZ-OK-2", sector_id="CANYON-WEST", captured_at_s=1712000220,
                slope_deg=4.5, crosswind_kt=11.0,
            ),
        ]

    def test_conflict_holds_board_visibility_but_blocks_release_and_weights(self) -> None:
        pipeline = HeliPadSelectionPipeline(":memory:")
        baseline = HeliPadSelectionPipeline(":memory:")
        try:
            summary = pipeline.commit_sortie_batch(
                "conflict-wave", "CONFLICT-SORTIE", CUTOFF, self.conflict_batch(), micro_batch_size=2
            )
            safe_only = [c for c in self.conflict_batch() if c.site_id != "LZ-CONF"]
            base_summary = baseline.commit_sortie_batch(
                "conflict-baseline", "CONFLICT-SORTIE", CUTOFF, safe_only, micro_batch_size=2
            )

            self.assertEqual(summary.conflicted_count, 1)
            self.assertEqual(summary.quarantined_count, 0)
            self.assertEqual(summary.active_site_count, 2)

            conf = next(e for e in summary.rankings if e.site_id == "LZ-CONF")
            self.assertEqual(conf.status, "conflict_hold")
            self.assertFalse(conf.released)
            self.assertIn("conflicting_remeasurements", conf.hold_reason)
            self.assertIn("wire_strike_clearance", conf.hold_reason)

            released = [e.site_id for e in summary.rankings if e.status == "released"]
            self.assertEqual(released, ["LZ-OK-1", "LZ-OK-2"])

            board_conf = next(e for e in summary.board if e.site_id == "LZ-CONF")
            self.assertEqual(board_conf.status, "conflict_hold")
            self.assertEqual({e.status for e in summary.board}, {"released", "conflict_hold"})

            holds = pipeline.ledger.list_holds()
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0]["site_id"], "LZ-CONF")
            self.assertTrue(holds[0]["reason"].startswith("conflicting_remeasurements"))
            self.assertGreater(holds[0]["risk_score"], 0.5)

            # The released cohort is computed exactly as if the conflict pair never arrived.
            self.assertEqual(
                pipeline.ledger.get_active_version().weights,
                baseline.ledger.get_active_version().weights,
            )
            self.assertEqual(summary.state_digest, base_summary.state_digest)
        finally:
            pipeline.close()
            baseline.close()

    def test_warning_band_disagreement_also_holds(self) -> None:
        batch = [
            make_site("LZ-MILD", captured_at_s=1712000300, wire_proximity_m=200.0),
            make_site(
                "LZ-MILD", captured_at_s=1712000305,
                wire_proximity_m=60.0, slope_deg=6.0, crosswind_kt=14.0,
            ),
            make_site("LZ-KEEP", sector_id="CANYON-WEST", captured_at_s=1712000310),
        ]
        pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            summary = pipeline.commit_sortie_batch(
                "mild-conflict", "MILD", CUTOFF, batch, micro_batch_size=2
            )
            self.assertEqual(summary.conflicted_count, 1)
            self.assertEqual(summary.active_site_count, 1)
            conf = next(e for e in summary.rankings if e.site_id == "LZ-MILD")
            self.assertEqual(conf.status, "conflict_hold")
            self.assertIn("wire_warning_disagreement", conf.hold_reason)
        finally:
            pipeline.close()

    def test_obstruction_status_contradiction_holds(self) -> None:
        batch = [
            make_site("LZ-OBX", captured_at_s=1712000400),
            make_site("LZ-OBX", captured_at_s=1712000405, obstructed=True),
        ]
        pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            summary = pipeline.commit_sortie_batch(
                "obx-conflict", "OBX", CUTOFF, batch, micro_batch_size=1
            )
            self.assertEqual(summary.conflicted_count, 1)
            self.assertEqual(summary.active_site_count, 0)
            hold = pipeline.ledger.list_holds()[0]
            self.assertIn("obstruction_status", hold["reason"])
            conf = next(e for e in summary.rankings if e.site_id == "LZ-OBX")
            self.assertEqual(conf.status, "conflict_hold")
        finally:
            pipeline.close()

    def test_resolving_report_releases_pad_while_hold_ledger_retained(self) -> None:
        pipeline = HeliPadSelectionPipeline(":memory:")
        try:
            first = pipeline.commit_sortie_batch(
                "resolve-wave-1", "RESOLVE", CUTOFF, self.conflict_batch(), micro_batch_size=2
            )
            self.assertEqual(first.conflicted_count, 1)

            resolving = [make_site(
                "LZ-CONF", captured_at_s=1712000500,
                wire_proximity_m=210.0, slope_deg=3.3, label_suitability=0.9,
            )]
            second = pipeline.commit_sortie_batch(
                "resolve-wave-2", "RESOLVE", CUTOFF, resolving, micro_batch_size=1
            )
            self.assertEqual(second.conflicted_count, 0)
            pad = next(e for e in second.rankings if e.site_id == "LZ-CONF")
            self.assertEqual(pad.status, "released")
            self.assertTrue(pad.released)

            holds = pipeline.ledger.list_holds()
            self.assertEqual(len(holds), 1)
            self.assertEqual(holds[0]["commit_key"], "resolve-wave-1")
            self.assertEqual(holds[0]["site_id"], "LZ-CONF")
        finally:
            pipeline.close()

    def test_http_conflict_payload_surfaces_board_status(self) -> None:
        pipeline = HeliPadSelectionPipeline(":memory:")
        router = HeliPadHttpRouter(pipeline)
        try:
            body = {
                "commit_key": "http-conflict",
                "sortie_id": "HTTP-CONFLICT",
                "cutoff_ts_s": CUTOFF,
                "policy_epoch": 1,
                "micro_batch_size": 2,
                "candidates": [
                    {
                        "site_id": "LZ-HTTP-CONF", "sector_id": "RIDGE-NORTH",
                        "captured_at_s": 1712000200, "slope_deg": 3.2, "density_alt_ft": 6100.0,
                        "crosswind_kt": 7.4, "approach_clearance_m": 195.0,
                        "wire_proximity_m": 200.0, "dust_index": 0.15,
                        "label_suitability": 0.9, "sample_weight": 1.1,
                    },
                    {
                        "site_id": "LZ-HTTP-CONF", "sector_id": "RIDGE-NORTH",
                        "captured_at_s": 1712000205, "slope_deg": 10.0, "density_alt_ft": 7000.0,
                        "crosswind_kt": 22.0, "approach_clearance_m": 80.0,
                        "wire_proximity_m": 12.0, "dust_index": 0.9,
                        "label_suitability": 0.2, "sample_weight": 1.0,
                    },
                    {
                        "site_id": "LZ-HTTP-OK", "sector_id": "CANYON-WEST",
                        "captured_at_s": 1712000210, "slope_deg": 4.0, "density_alt_ft": 5600.0,
                        "crosswind_kt": 9.0, "approach_clearance_m": 160.0,
                        "wire_proximity_m": 180.0, "dust_index": 0.25,
                        "label_suitability": 0.8, "sample_weight": 1.0,
                    },
                ],
            }
            status, payload = router.dispatch("POST", "/api/v1/helipad/commit", body)
            self.assertEqual(status, 200)
            self.assertEqual(payload["conflicted_count"], 1)
            self.assertEqual(payload["active_site_count"], 1)
            conf = next(r for r in payload["rankings"] if r["site_id"] == "LZ-HTTP-CONF")
            self.assertEqual(conf["status"], "conflict_hold")
            self.assertFalse(conf["released"])
            _, versions = router.dispatch("GET", "/api/v1/helipad/versions")
            self.assertTrue(any(
                h["site_id"] == "LZ-HTTP-CONF" and "conflicting_remeasurements" in h["reason"]
                for h in versions["hazard_holds"]
            ))
        finally:
            pipeline.close()


class TestResumeAndVersionSwitch(unittest.TestCase):
    def test_replay_after_rollback_returns_exact_previous_board(self) -> None:
        batch = [
            make_site("LZ-R-A", captured_at_s=1712000100),
            make_site("LZ-R-B", sector_id="CANYON-WEST", captured_at_s=1712000110),
            hv_pad(),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "resume.sqlite3")
            pipeline = HeliPadSelectionPipeline(db_path)
            try:
                first = pipeline.commit_sortie_batch(
                    "resume-key", "RESUME", CUTOFF, batch, micro_batch_size=2, policy_epoch=1
                )
                self.assertFalse(first.idempotent_replay)
                board_before = board_signature(first)
                rank_before = ranking_signature(first)
                digest_before = first.state_digest
                version_before = first.version_id

                rollback = pipeline.rollback_version(1)
                self.assertGreater(rollback.new_policy_epoch, 1)

                # Retry the interrupted wave with the same payload/epoch.
                replay = pipeline.commit_sortie_batch(
                    "resume-key", "RESUME", CUTOFF, batch, micro_batch_size=2, policy_epoch=1
                )
                self.assertTrue(replay.idempotent_replay)
                self.assertEqual(replay.version_id, version_before)
                self.assertEqual(replay.state_digest, digest_before)
                self.assertEqual(board_signature(replay), board_before)
                self.assertEqual(ranking_signature(replay), rank_before)

                versions = pipeline.get_versions_overview()["versions"]
                self.assertGreaterEqual(len(versions), 3)
                self.assertTrue(any(v["rolled_back_from"] is not None for v in versions))
            finally:
                pipeline.close()

    def test_concurrent_same_key_commits_exactly_once(self) -> None:
        pipeline = HeliPadSelectionPipeline(":memory:")
        outcomes: list[tuple] = []
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            try:
                summary = pipeline.commit_sortie_batch(
                    "shared-concurrent-key", "CONC", CUTOFF, safe_pair(), micro_batch_size=1
                )
                outcomes.append((summary.idempotent_replay, summary.version_id, summary.state_digest))
            except Exception as exc:  # pragma: no cover - failure path reported below
                outcomes.append(("error", type(exc).__name__, str(exc)))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        pipeline.close()

        self.assertEqual(len(outcomes), 8)
        self.assertNotIn("error", [o[0] for o in outcomes])
        fresh = [o for o in outcomes if o[0] is False]
        replays = [o for o in outcomes if o[0] is True]
        self.assertEqual(len(fresh), 1)
        self.assertEqual(len(replays), 7)
        self.assertEqual(len({o[1] for o in outcomes}), 1)
        self.assertEqual(len({o[2] for o in outcomes}), 1)

    def test_chunked_and_full_boards_weights_agree_for_incident_batch(self) -> None:
        batch = self._incident_batch()
        references: dict[int, tuple] = {}
        weight_sets: set[tuple[float, ...]] = set()
        digest_set: set[str] = set()
        for micro_batch in (1, 3, 64):
            pipeline = HeliPadSelectionPipeline(":memory:")
            try:
                summary = pipeline.commit_sortie_batch(
                    f"parity-mbs-{micro_batch}", "PARITY", CUTOFF, batch,
                    micro_batch_size=micro_batch,
                )
                references[micro_batch] = (
                    ranking_signature(summary), board_signature(summary)
                )
                weight_sets.add(pipeline.ledger.get_active_version().weights)
                digest_set.add(summary.state_digest)
            finally:
                pipeline.close()
        self.assertEqual(references[1], references[3])
        self.assertEqual(references[3], references[64])
        self.assertEqual(len(weight_sets), 1)
        self.assertEqual(len(digest_set), 1)

    @staticmethod
    def _incident_batch() -> list[LandingZoneTelemetry]:
        return [
            make_site("LZ-P-1", captured_at_s=1712000100),
            make_site("LZ-P-DUP", captured_at_s=1712000105, slope_deg=3.6),
            make_site("LZ-P-DUP", captured_at_s=1712000108, slope_deg=3.8),
            make_site("LZ-P-2", sector_id="CANYON-WEST", captured_at_s=1712000120,
                      slope_deg=5.2, crosswind_kt=12.5),
            hv_pad(),
            make_site(
                "LZ-P-CONF", captured_at_s=1712000130, wire_proximity_m=190.0,
                sector_id="CANYON-SOUTH",
            ),
            make_site(
                "LZ-P-CONF", captured_at_s=1712000135, wire_proximity_m=11.0, dust_index=0.91,
                slope_deg=10.5, crosswind_kt=21.0, approach_clearance_m=70.0,
                sector_id="CANYON-SOUTH",
            ),
        ]


class TestDoubleReportScaling(unittest.TestCase):
    def test_verifier_memory_probe_holds_two_x_bound(self) -> None:
        verifier = PadRankVerifier()
        report = verifier.probe_linear_memory(small_n=60, large_n=120, max_growth_ratio=2.0)
        self.assertTrue(report.linear_bound_ok, report)
        self.assertLessEqual(report.growth_ratio, 2.0)

    def test_end_to_end_double_report_time_and_memory(self) -> None:
        verifier = PadRankVerifier()
        probe = verifier.probe_double_report_scaling(small_n=120, large_n=240, max_ratio=2.2)
        self.assertLessEqual(probe["memory_growth_ratio"], 2.2, probe)
        self.assertLessEqual(probe["time_growth_ratio"], 2.5, probe)
        self.assertEqual(probe["small_board_entries"], 120)
        self.assertEqual(probe["large_board_entries"], 240)

    def test_cli_fault_replay_reports_scaling_probe(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "8"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["all_checks_passed"])
        scaling = out["scaling_probe"]
        self.assertLessEqual(scaling["memory_growth_ratio"], 2.2)
        self.assertLessEqual(scaling["time_growth_ratio"], 2.5)


if __name__ == "__main__":
    unittest.main()

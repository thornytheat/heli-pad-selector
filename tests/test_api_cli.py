"""Unit tests for HTTP API routing, lightweight localhost smoke test, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from heli_pad_selector.cli import main as cli_main
from heli_pad_selector.http_api import HeliPadHttpRouter, create_http_server
from heli_pad_selector.pipeline import HeliPadSelectionPipeline


def _sample_commit_body(commit_key: str = "api-wave-1", policy_epoch: int = 1) -> dict:
    return {
        "commit_key": commit_key,
        "sortie_id": "API-SORTIE-01",
        "cutoff_ts_s": 1712000600,
        "policy_epoch": policy_epoch,
        "micro_batch_size": 2,
        "candidates": [
            {
                "site_id": "LZ-API-01",
                "sector_id": "RIDGE-NORTH",
                "captured_at_s": 1712000100,
                "slope_deg": 3.2,
                "density_alt_ft": 6100.0,
                "crosswind_kt": 7.4,
                "approach_clearance_m": 195.0,
                "wire_proximity_m": 220.0,
                "dust_index": 0.15,
                "label_suitability": 0.90,
                "sample_weight": 1.1,
            },
            {
                "site_id": "LZ-API-02",
                "sector_id": "CANYON-WEST",
                "captured_at_s": 1712000200,
                "slope_deg": 5.5,
                "density_alt_ft": 6350.0,
                "crosswind_kt": 12.1,
                "approach_clearance_m": 145.0,
                "wire_proximity_m": 150.0,
                "dust_index": 0.30,
                "label_suitability": 0.71,
                "sample_weight": 1.0,
            },
            {
                "site_id": "LZ-API-HAZ",
                "sector_id": "CANYON-WEST",
                "captured_at_s": 1712000250,
                "slope_deg": 9.8,
                "density_alt_ft": 6800.0,
                "crosswind_kt": 22.0,
                "approach_clearance_m": 80.0,
                "wire_proximity_m": 15.0,
                "dust_index": 0.92,
                "label_suitability": 0.15,
                "sample_weight": 1.0,
            },
        ],
    }


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = HeliPadSelectionPipeline(db_path=":memory:")
        self.router = HeliPadHttpRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        st_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(health["status"], "ok")

        st_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertTrue(
            {"/healthz", "/routes", "/api/v1/helipad/commit", "/api/v1/helipad/versions", "/api/v1/helipad/rollback", "/api/v1/helipad/retract"}.issubset(paths)
        )

    def test_commit_versions_retract_and_rollback_flow(self) -> None:
        st, body = self.router.dispatch("POST", "/api/v1/helipad/commit", _sample_commit_body())
        self.assertEqual(st, 200)
        self.assertEqual(body["active_site_count"], 2)
        self.assertEqual(body["quarantined_count"], 1)
        self.assertEqual(body["version_id"], 2)

        st_ret, ret_body = self.router.dispatch(
            "POST",
            "/api/v1/helipad/retract",
            {
                "retract_commit_key": "ret-1",
                "source_commit_key": "api-wave-1",
                "site_ids": ["LZ-API-02"],
            },
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(ret_body["remaining_active_count"], 1)

        st_rb, rb_body = self.router.dispatch("POST", "/api/v1/helipad/rollback", {"target_version_id": 1})
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["new_policy_epoch"], 2)

        st_stale, stale_body = self.router.dispatch(
            "POST", "/api/v1/helipad/commit", _sample_commit_body("api-wave-stale", policy_epoch=1)
        )
        self.assertEqual(st_stale, 409)
        self.assertEqual(stale_body["code"], "version_or_epoch_conflict")

        st_v, versions = self.router.dispatch("GET", "/api/v1/helipad/versions?limit=20")
        self.assertEqual(st_v, 200)
        self.assertEqual(versions["active_policy_epoch"], 2)
        self.assertEqual(len(versions["hazard_holds"]), 1)

    def test_bad_request_and_not_found_handling(self) -> None:
        st_404, _ = self.router.dispatch("GET", "/api/v1/missing")
        self.assertEqual(st_404, 404)
        st_400, _ = self.router.dispatch("POST", "/api/v1/helipad/commit", {"commit_key": "bad"})
        self.assertEqual(st_400, 400)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_commands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertTrue(demo_out["idempotent_replay_verified"])

        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            rc_b = cli_main(["bench", "--items", "12", "--batches", "2"])
        self.assertEqual(rc_b, 0)
        bench_out = json.loads(buf_b.getvalue())
        self.assertGreater(bench_out["throughput_items_per_sec"], 0.0)
        self.assertIn("peak_memory_kb", bench_out)

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--items", "16"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["all_checks_passed"])
        self.assertTrue(out["parity"]["passed"])
        self.assertTrue(out["fault_replay"]["all_passed"])


if __name__ == "__main__":
    unittest.main()

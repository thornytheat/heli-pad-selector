"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from heli_pad_selector.http_api import create_http_server
from heli_pad_selector.pad_rank_verifier import PadRankVerifier
from heli_pad_selector.pipeline import HeliPadSelectionPipeline
from heli_pad_selector.sortie_site_in import LandingZoneTelemetry, SortieWindowSpec


def _load_sample_candidates() -> tuple[int, list[LandingZoneTelemetry]]:
    project_root = Path(__file__).resolve().parents[2]
    sample_dir = project_root / "sample_data"
    candidates: list[LandingZoneTelemetry] = []
    cutoff_ts_s = 1712000600
    for filename in ("ridge_sector_alpha.json", "canyon_sector_beta.json"):
        path = sample_dir / filename
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        cutoff_ts_s = int(payload.get("cutoff_ts_s", cutoff_ts_s))
        epoch = int(payload.get("policy_epoch", 1))
        for item in payload.get("candidates", []):
            candidates.append(LandingZoneTelemetry.from_dict(item, default_epoch=epoch))
    if not candidates:
        verifier = PadRankVerifier()
        candidates = verifier.generate_synthetic_sortie(count=12, cutoff_ts_s=cutoff_ts_s)
    return cutoff_ts_s, candidates


def run_demo() -> dict[str, Any]:
    """Execute end-to-end sample rescue sortie commit, retraction, and diagnostics."""
    cutoff_ts_s, candidates = _load_sample_candidates()
    pipeline = HeliPadSelectionPipeline(db_path=":memory:")
    try:
        commit_summary = pipeline.commit_sortie_batch(
            commit_key="demo-sortie-wave-1",
            sortie_id="DEMO-RESCUE-SORTIE",
            cutoff_ts_s=cutoff_ts_s,
            candidates=candidates,
            micro_batch_size=3,
        )
        replay_summary = pipeline.commit_sortie_batch(
            commit_key="demo-sortie-wave-1",
            sortie_id="DEMO-RESCUE-SORTIE",
            cutoff_ts_s=cutoff_ts_s,
            candidates=candidates,
            micro_batch_size=3,
        )
        released_rankings = [entry for entry in commit_summary.rankings if entry.status == "released"]
        ranking_pool = released_rankings or list(commit_summary.rankings)
        retract_target = ranking_pool[-1].site_id if ranking_pool else "LZ-ALPHA-02"
        retract_receipt = pipeline.retract_sites(
            retract_commit_key="demo-retract-1",
            source_commit_key="demo-sortie-wave-1",
            site_ids=[retract_target],
        )
        overview = pipeline.get_versions_overview()
        return {
            "command": "demo",
            "commit": commit_summary.to_dict(),
            "idempotent_replay_verified": replay_summary.idempotent_replay,
            "retraction": {
                "retracted_site_id": retract_target,
                "remaining_active_count": retract_receipt.remaining_active_count,
                "new_state_digest": retract_receipt.new_state_digest,
            },
            "versions_count": len(overview["versions"]),
            "hazard_holds_count": len(overview["hazard_holds"]),
        }
    finally:
        pipeline.close()


def run_bench(items: int, batches: int) -> dict[str, Any]:
    """Run micro-batch throughput, latency p95, and peak memory benchmark."""
    verifier = PadRankVerifier()
    batch_latencies_ms: list[float] = []
    tracemalloc.start()
    t_start = time.perf_counter()
    pipeline = HeliPadSelectionPipeline(db_path=":memory:")
    try:
        for batch_idx in range(batches):
            active = pipeline.ledger.get_active_version()
            candidates = verifier.generate_synthetic_sortie(
                count=items,
                cutoff_ts_s=1712000600 + batch_idx * 60,
                policy_epoch=active.policy_epoch,
                seed=100 + batch_idx,
            )
            t0 = time.perf_counter()
            pipeline.commit_sortie_batch(
                commit_key=f"bench-wave-{batch_idx}",
                sortie_id=f"BENCH-SORTIE-{batch_idx}",
                cutoff_ts_s=1712000600 + batch_idx * 60,
                candidates=candidates,
                micro_batch_size=max(1, items // 4),
            )
            batch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_elapsed_s = max(time.perf_counter() - t_start, 1e-6)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        pipeline.close()

    sorted_lat = sorted(batch_latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
    total_items = items * batches
    return {
        "command": "bench",
        "items_per_batch": items,
        "batches": batches,
        "total_items": total_items,
        "elapsed_ms": round(total_elapsed_s * 1000.0, 3),
        "throughput_items_per_sec": round(total_items / total_elapsed_s, 2),
        "p95_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        "peak_memory_kb": round(peak_bytes / 1024.0, 3),
    }


def run_fault_replay(items: int = 24) -> dict[str, Any]:
    """Execute 6-mode invariance parity, rollback fence replay, and linear memory probe."""
    verifier = PadRankVerifier()
    cutoff_ts_s = 1712000600
    candidates = verifier.generate_synthetic_sortie(count=items, cutoff_ts_s=cutoff_ts_s, seed=77)
    window = SortieWindowSpec(sortie_id="FAULT-REPLAY-SORTIE", cutoff_ts_s=cutoff_ts_s, policy_epoch=1)
    parity = verifier.verify_invariance(candidates, window)
    faults = verifier.run_fault_replay(candidates, window)
    memory = verifier.probe_linear_memory(small_n=80, large_n=160)
    scaling = verifier.probe_double_report_scaling(small_n=200, large_n=400)
    return {
        "command": "fault-replay",
        "parity": parity.to_dict(),
        "fault_replay": faults.to_dict(),
        "memory_probe": memory.to_dict(),
        "scaling_probe": scaling,
        "all_checks_passed": parity.passed and faults.all_passed and memory.linear_bound_ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="heli-pad-selector",
        description="Emergency rescue helicopter landing-zone selection and micro-batch engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run sample rescue sortie diagnostics and print JSON.")

    bench_p = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory.")
    bench_p.add_argument("--items", type=int, default=64, help="Candidate landing zones per batch.")
    bench_p.add_argument("--batches", type=int, default=5, help="Number of sortie waves to commit.")

    fault_p = sub.add_parser("fault-replay", help="Verify 6-mode parity and rollback/retraction faults.")
    fault_p.add_argument("--items", type=int, default=24, help="Synthetic landing-zone count.")

    serve_p = sub.add_parser("serve", help="Start the standard-library HTTP API server.")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port number.")
    serve_p.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("HELIPAD_DB_PATH", ":memory:"),
        help="SQLite checkpoint path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), indent=2, sort_keys=True))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(items=max(4, args.items), batches=max(1, args.batches)), indent=2, sort_keys=True))
        return 0
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(items=max(8, args.items)), indent=2, sort_keys=True))
        return 0
    if args.command == "serve":
        pipeline = HeliPadSelectionPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

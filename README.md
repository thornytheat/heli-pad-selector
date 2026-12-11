> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Emergency Rescue Helicopter Landing-Zone Selector (`heli_pad_selector`)

A standalone Python 3.11 standard-library engine for emergency rescue helicopter wilderness landing-zone selection, micro-batch ranking gradient accumulation, and deterministic landing-zone ranking parity across search-and-rescue sectors.

## Quickstart

No third-party dependencies or virtual environment setup are required; Python 3.11+ runs the test suite and CLI directly.

```bash
# Run unit tests with stdlib unittest
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Or run with pytest if installed
PYTHONPATH=src pytest -q

# Run sample rescue sortie diagnostics
PYTHONPATH=src python3 -m heli_pad_selector.cli demo

# Run micro-batch throughput and memory benchmark
PYTHONPATH=src python3 -m heli_pad_selector.cli bench --items 64 --batches 5

# Run 6-mode ranking parity and rollback/retraction fault replay
PYTHONPATH=src python3 -m heli_pad_selector.cli fault-replay --items 24

# Start the local HTTP API server
PYTHONPATH=src python3 -m heli_pad_selector.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Modules

The codebase is organized as an acyclic seven-module pipeline under `src/heli_pad_selector/`:

| Subpackage | Responsibility |
| --- | --- |
| `sortie_site_in` | Causal dispatch cutoff filtering, obstructed/padding mask isolation, canonical `(sector_id, site_id, captured_at_s)` ordering, and micro-batch slicing. |
| `wind_slope_norm` | Re-anchored integer-scaled centered moments for slope, density altitude, crosswind, and approach clearance; empty-sector and zero-variance guards; bounded downdraft confidence scaling. |
| `rotor_hazard_gate` | Wire-strike and brownout dust attenuation/quarantine gating, max-shifted exponential risk normalization, and monotonic safety-policy epoch fencing. |
| `sector_shard_fold` | Exact `1e9` integer micro-unit commutative accumulator across rescue sectors guaranteeing order, partition, shard, and padding invariance plus exact late-site retraction. |
| `dispatch_grad_acc` | Exact micro-batch site-ranking gradient accumulation, wave-level L2 norm clipping, sortie-wave step-size decay, and version/epoch fencing. |
| `airfield_ckpt_wal` | SQLite WAL checkpoint ledger (`airfield_versions`, `sortie_commits`, `hazard_holds`) with `BEGIN IMMEDIATE` optimistic locking, idempotent commits, retraction, and rollback epoch bumps. |
| `pad_rank_verifier` | Six-mode invariance parity harness (`single_item`, `micro_batch`, `full_batch`, `shuffled`, `multi_sector`, `padded_obstructed`), fault-replay verifier, and `tracemalloc` linear-memory probe. |

Additional specifications are documented in [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md).

## HTTP API & Phase-2 Extension Roadmap

Available HTTP endpoints exposed by `heli_pad_selector.http_api`:

- `GET /healthz`: Liveness status, active version ID, active policy epoch, and SQLite journal mode.
- `GET /routes`: JSON catalog of supported routes.
- `POST /api/v1/helipad/commit`: Submit a candidate landing-zone batch with idempotent `commit_key`, causal `cutoff_ts_s`, and optional `expected_version_id`.
- `GET /api/v1/helipad/versions`: Inspect historical and active airfield versions alongside persisted `hazard_holds`.
- `POST /api/v1/helipad/rollback`: Restore weights from a target historical version and bump `policy_epoch` to fence stale accumulators.
- `POST /api/v1/helipad/retract`: Subtract late-invalidated landing zones from a committed sector fold state.

Planned phase-2 extension points:

1. **Multi-aircraft rotor-class profiles**: Extend `HazardGatePolicy` and `LandingZoneTelemetry` to parameterize clearance and slope limits per helicopter airframe class (light utility vs heavy lift).
2. **Terrain elevation tile pre-filtering**: Add a spatial pre-ingestion adapter ahead of `sortie_site_in` to ingest tiled elevation contours and compute approach glide-path slope automatically.
3. **Signed telemetry attestation**: Attach cryptographic operator signatures to `sortie_commits` so field spotter retractions carry verifiable audit chains.

## Optional Docker Deployment

If containerized execution is preferred, launch the single-service container stack mapped to host port `18441`:

```bash
docker compose up -d --build
curl http://127.0.0.1:18441/healthz
docker compose down
```

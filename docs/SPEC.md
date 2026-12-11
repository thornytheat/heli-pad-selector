# Interface & Data Specification: `heli_pad_selector`

## 1. Telemetry Input Contract (`LandingZoneTelemetry`)

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `site_id` | `str` | Non-empty for active sites | Candidate landing-zone identifier (`PAD_*` / `SENTINEL_*` treated as masked). |
| `sector_id` | `str` | Non-empty | Search-and-rescue sector partition key. |
| `captured_at_s` | `int` | `min_ts_s <= captured_at_s <= cutoff_ts_s` | Recon observation Unix timestamp in seconds. |
| `slope_deg` | `float` | Finite | Ground inclination angle in degrees. |
| `density_alt_ft` | `float` | Finite | Local pressure/temperature adjusted altitude in feet. |
| `crosswind_kt` | `float` | Finite | Crosswind gust speed in knots. |
| `approach_clearance_m` | `float` | Finite | Obstacle-free approach corridor length in meters. |
| `wire_proximity_m` | `float` | Finite (default `200.0`) | Distance to nearest overhead power/cable hazard in meters. |
| `dust_index` | `float` | Finite (default `0.2`) | Rotorwash brownout particulate severity in `[0, 1]`. |
| `label_suitability` | `float` | `[0.0, 1.0]` | Spotter suitability score used for ranking gradient supervision. |
| `sample_weight` | `float` | `> 0.0` for active sites | Recon confidence multiplier. |
| `obstructed` | `bool` | Default `false` | Marks terrain debris/flooding obstruction (masked to zero weight). |
| `is_padding` | `bool` | Default `false` | Marks synthetic padding slot (masked to zero weight). |
| `policy_epoch` | `int` | `>= 1` | Safety-policy generation tag checked against active ledger epoch. |

## 2. SQLite WAL Checkpoint Schema (`airfield_ckpt_wal`)

All writes execute inside explicit `BEGIN IMMEDIATE` transactions with `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`.

- **`airfield_versions`**: `version_id` (PK), `policy_epoch`, `wave_index`, `weights_json`, `bias`, `state_digest`, `is_active`, `rolled_back_from`, `created_at_s`.
- **`sortie_commits`**: `commit_key` (PK), `version_id` (FK), `policy_epoch`, `payload_digest`, `sector_count`, `active_site_count`, `retracted_count`, `grad_micro_json`, `fold_state_json`, `status`, `created_at_s`.
- **`hazard_holds`**: `hold_id` (PK), `commit_key` (FK), `site_id`, `sector_id`, `reason`, `risk_score`, `policy_epoch`, `created_at_s`.

## 3. HTTP API Contract

### `GET /healthz`
Returns `200 OK` with `status`, `service`, `active_version_id`, `active_policy_epoch`, and `journal_mode`.

### `GET /routes`
Returns `200 OK` with the JSON route catalog.

### `POST /api/v1/helipad/commit`
Request JSON:
```json
{
  "commit_key": "sortie-wave-101",
  "sortie_id": "SORTIE-ALPHA",
  "cutoff_ts_s": 1712000600,
  "policy_epoch": 1,
  "micro_batch_size": 4,
  "expected_version_id": 1,
  "candidates": []
}
```
Responses:
- `200 OK`: Commit receipt (`version_id`, `policy_epoch`, `active_site_count`, `quarantined_count`, `idempotent_replay`, `state_digest`, `rankings`).
- `400 Bad Request`: Malformed JSON or invalid telemetry schema.
- `409 Conflict`: Optimistic version conflict, idempotency payload digest mismatch, or stale `policy_epoch`.

### `GET /api/v1/helipad/versions?limit=50`
Returns `200 OK` with `active_version_id`, `active_policy_epoch`, `journal_mode`, `versions`, and `hazard_holds`.

### `POST /api/v1/helipad/rollback`
Request JSON: `{"target_version_id": 1}`.
Restores historical weights/bias, bumps `policy_epoch`, and returns `200 OK` with `new_version_id` and `new_policy_epoch`.

### `POST /api/v1/helipad/retract`
Request JSON: `{"retract_commit_key": "ret-1", "source_commit_key": "sortie-wave-101", "site_ids": ["LZ-ALPHA-02"]}`.
Subtracts specified sites in exact `1e9` micro-units and returns `200 OK` with `remaining_active_count` and `new_state_digest`.

## 4. CLI Contract (`python3 -m heli_pad_selector.cli`)

- `demo`: Executes sample dataset commit, idempotent replay, retraction, and emits structured JSON.
- `bench --items N --batches B`: Outputs `throughput_items_per_sec`, `p95_ms`, `elapsed_ms`, and `peak_memory_kb`.
- `fault-replay --items N`: Outputs 6-mode parity verification, rollback/retraction fault replay, and `tracemalloc` linear-memory probe JSON.
- `serve --host H --port P --db-path PATH`: Starts `ThreadingHTTPServer`.

## 5. Phase-2 Extension Contracts

- **Multi-Airframe Threshold Registry**: Future `policy_profile` field on `POST /api/v1/helipad/commit` to bind rotor class limits without changing existing payload fields.
- **Batch Export Endpoint**: Future `GET /api/v1/helipad/commits/{commit_key}` endpoint to stream full ranked CSV/JSON manifests for flight-dispatch tablets.

## 6. Rescue-Incident Semantics (Pad Reconciliation & Isolation)

The console must keep safety isolation audit-complete while preserving strict ranking/weight parity.

### 6.1 One physical helipad = one seat

The identity of a landing pad is the canonical pair `(sector_id, site_id)`. `SortieSiteIngestor.ingest` collapses every concurrent re-measurement of the same pad into a single `SanitizedSiteRecord` (the newest `captured_at_s`, `record_digest` tie-break) and emits a `PadReconciliation` with `report_count` and the full `PadReportFact` list. The collapse happens once on the complete slice before micro-batch slicing, so `single_item`, `micro_batch`, `full_batch`, shuffled, and sector-shard modes all assign exactly one seat per pad and produce identical digests/weights.

### 6.2 Isolated hazard pads are ledger-only for ranking math

A pad quarantined by `RotorHazardGate` (e.g. `wire_strike_clearance` near a high-voltage line) is persisted as a `hazard_holds` row but removed from normalization moments, sector folding, and gradient accumulation. The pipeline runs a deterministic removal fixed point (re-anchor moments over the surviving cohort until a gate pass yields no new holds). Consequently the commit `rankings`, per-site `score_micro`, and updated model weights are bit-identical to a wave that never received the isolated pad, while `GET /api/v1/helipad/versions` still returns the hold in the alarm ledger.

### 6.3 Contradictory re-measurements: visible but not released

When reports of one pad disagree on the active safety posture (one clears the wire/dust thresholds while another breaches them or enters the warning band, or obstruction status conflicts), `RotorHazardGate.detect_pad_conflict` issues a `conflicting_remeasurements:<reason>` hold using the conservative (closest wire / heaviest dust) risk score. The pad is still returned on the board (`rankings` and `board`) with `status="conflict_hold"`, `"released": false`, and a provisional score, so dispatchers see the usable candidate immediately; it contributes no fold mass and no gradient/weight update until a later consistent resolving wave commits the pad as `status="released"`. The original conflict hold remains in the append-only alarm ledger.

Commit receipts additionally expose `conflicted_count` and a full `board` list; each ranking/board entry carries `status` (`released` | `conflict_hold` | `quarantined`), `released`, and `hold_reason`. `rankings` contains released pads plus conflict holds; `board` additionally contains definitively quarantined pads.

### 6.4 Resume after version switch and concurrency

`commit_sortie_batch` serializes waves per pipeline instance with a re-entrant lock and fast-paths an identical `commit_key` payload to the persisted wave board (including the stored `wave_meta.board`), so an interrupted/retried wave after a rollback epoch bump returns the exact previous ranking and digest. Concurrent submissions sharing a `commit_key` commit exactly once; distinct keys serialize through the ledger's `BEGIN IMMEDIATE` optimistic locking.

### 6.5 Double-report scaling bound

Ingestion reconciliation, the isolation fixed point, folding, and board assembly are all O(N) time and O(N) memory with no pairwise nesting. `PadRankVerifier.probe_double_report_scaling` measures end-to-end board time and tracemalloc peak at N versus 2N reports; both growth ratios must stay at or below 2.0 (the field contract: doubling recon reports at most doubles time-to-board and peak memory).


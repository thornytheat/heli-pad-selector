# System Design: `heli_pad_selector`

## 1. Design Objectives

`heli_pad_selector` ranks candidate wilderness landing zones for emergency rescue helicopters while updating ranking weights via micro-batch gradient accumulation. The core requirement is strict numerical reproducibility: regardless of whether recon observations arrive one site at a time, in micro-batches, per sector shard, in arbitrary network arrival order, or padded with obstructed/sentinel slots, the resulting standardized statistics, site rankings, accumulated gradients, and updated weights must be identical.

## 2. Layered Acyclic Dependency Graph

The seven domain subpackages form a strict directed acyclic graph with cross-package access restricted to public facades (`__init__.py`, `contracts.py`, `service.py`):

```text
sortie_site_in
   |
   v
wind_slope_norm
   |
   v
rotor_hazard_gate
   |
   v
sector_shard_fold
   |
   v
dispatch_grad_acc
   |
   v
airfield_ckpt_wal
   |
   v
pad_rank_verifier
```

Top-level orchestration (`pipeline.py`), HTTP serving (`http_api.py`), and CLI entrypoints (`cli.py`) sit above the domain layers without introducing reverse dependencies.

## 3. Numerical Invariance Mechanisms

### 3.1 Causal Dispatch Cutoff & Mask Isolation
`SortieSiteIngestor` drops any observation with `captured_at_s > cutoff_ts_s` or `captured_at_s < min_ts_s` so post-dispatch wind shifts never leak into an active sortie wave. Records flagged as `obstructed=True`, `is_padding=True`, or carrying sentinel prefixes (`PAD_`, `SENTINEL_`, `MASKED_`) are assigned `active_mask=0` and `effective_weight=0.0`, guaranteeing exact zero contribution in every downstream accumulator. Active sites are keyed and sorted canonically by `(sector_id, site_id, captured_at_s, digest)`.

### 3.2 Re-Anchored Integer-Scaled Centered Moments
Terrain and weather features (`slope_deg`, `density_alt_ft`, `crosswind_kt`, `approach_clearance_m`) frequently carry large constant baselines (for instance high-elevation plateaus). `WindSlopeNormalizer` quantizes values to micro-units (`1e6`), shifts each partition relative to its minimum quantized anchor, and tracks exact integer tuples `(weight_q, anchor_q, sum_shifted_q, sum_sq_shifted_q)`.

When merging two partitions with anchors `a` and `b`, both are re-anchored to `c = min(a, b)` using exact integer shifts:
- `S1_new = S1 + W * (a - c)`
- `S2_new = S2 + 2 * (a - c) * S1 + W * (a - c)^2`

Variance is computed from the exact non-negative integer numerator `W * S2 - S1^2`, eliminating catastrophic cancellation while making partition merging strictly associative and commutative. Empty sectors and constant features fall back cleanly to safe unit scales (`1.0`) with collapsed dimensions explicitly recorded.

### 3.3 Extreme-Value Safe Risk & Downdraft Scaling
Both `wind_slope_norm` and `rotor_hazard_gate` perform exponential normalization by subtracting the maximum scaled logit prior to exponentiation and clamping negative exponents at `-700.0`. Single-site logistic margins split around `0.0` so extreme positive or negative inputs (`+1200.0` / `-1200.0`) remain finite and never produce `inf` or `NaN`.

### 3.4 Exact `1e9` Micro-Unit Commutative Sector Folding & Retraction
`SectorShardFolder` scores active sites and accumulates weighted scores and weighted feature sums in `1e9` integer micro-units (`MICRO_SCALE = 1_000_000_000`). Because integer addition is exact, folding single records, micro-batches, shuffled lists, or per-sector shards produces identical integer totals and identical SHA-256 active state digests. Late-site retraction subtracts invalidated sites exactly so the resulting state digest matches never having ingested those sites.

### 3.5 Wave-Level Micro-Batch Gradient Clipping & Rollback Fencing
`DispatchGradientAccumulator` accumulates per-site ranking gradients in `1e9` micro-units against a frozen `(version_id, policy_epoch)` snapshot and applies L2 norm clipping once at the wave boundary. Consequently, micro-batching never alters the clipped gradient direction or magnitude relative to full-batch updates.

When `AirfieldCheckpointLedger.rollback_to_version` restores an earlier checkpoint inside a `BEGIN IMMEDIATE` SQLite WAL transaction, it monotonically increments `policy_epoch`. Downstream `RotorHazardGate`, `SectorShardFolder`, and `DispatchGradientAccumulator` reject any record or gradient accumulator bearing a superseded epoch, preventing stale writes from contaminating the rolled-back state.

## 4. Phase-2 Extension Opportunities

- **Adaptive Sector Priors**: Incorporate historical rescue success rates per mountain sector into `SectorShardFolder` while keeping integer micro-unit commutativity intact.
- **Asynchronous Recon Stream Compaction**: Periodically compact superseded `sortie_commits` fold snapshots in `airfield_ckpt_wal` into periodic full checkpoints for multi-day disaster operations.
- **Airframe-Specific Safety Policies**: Allow `RotorHazardGate` to select wire and dust clearance rules dynamically by helicopter model without breaking monotonic epoch fencing.

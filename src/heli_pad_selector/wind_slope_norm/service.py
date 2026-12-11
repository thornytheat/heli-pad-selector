"""Re-anchored integer-scaled centered moments and safe downdraft weighting."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from heli_pad_selector.sortie_site_in.contracts import FEATURE_NAMES, SanitizedSiteRecord
from heli_pad_selector.wind_slope_norm.contracts import (
    FEATURE_COUNT,
    QUANT_SCALE,
    MomentDimensionState,
    NormalizationConfig,
    NormalizedSiteFeatures,
    SectorMomentState,
)


def _quantize(value: float) -> int:
    return int(round(value * QUANT_SCALE))


def _empty_moment_state() -> SectorMomentState:
    empty_dims = (
        MomentDimensionState.empty(),
        MomentDimensionState.empty(),
        MomentDimensionState.empty(),
        MomentDimensionState.empty(),
    )
    return SectorMomentState(
        active_count=0,
        total_weight_q=0,
        dims=empty_dims,
        means=(0.0, 0.0, 0.0, 0.0),
        stds=(0.0, 0.0, 0.0, 0.0),
        safe_scales=(1.0, 1.0, 1.0, 1.0),
        collapsed_dims=FEATURE_NAMES,
        is_empty=True,
    )


def _reanchor_dim(dim: MomentDimensionState, target_anchor_q: int) -> MomentDimensionState:
    if dim.is_empty() or dim.anchor_q == target_anchor_q:
        return dim
    delta = dim.anchor_q - target_anchor_q
    new_s1 = dim.sum_shifted_q + dim.weight_q * delta
    new_s2 = dim.sum_sq_shifted_q + 2 * delta * dim.sum_shifted_q + dim.weight_q * delta * delta
    return MomentDimensionState(dim.weight_q, target_anchor_q, new_s1, new_s2)


def _merge_two_dims(left: MomentDimensionState, right: MomentDimensionState) -> MomentDimensionState:
    if left.is_empty():
        return right
    if right.is_empty():
        return left
    target_anchor = left.anchor_q if left.anchor_q <= right.anchor_q else right.anchor_q
    a = _reanchor_dim(left, target_anchor)
    b = _reanchor_dim(right, target_anchor)
    return MomentDimensionState(
        a.weight_q + b.weight_q, target_anchor, a.sum_shifted_q + b.sum_shifted_q, a.sum_sq_shifted_q + b.sum_sq_shifted_q
    )


def _dim_mean_and_std(dim: MomentDimensionState) -> tuple[float, float]:
    if dim.is_empty():
        return 0.0, 0.0
    mean_val = (dim.anchor_q + dim.sum_shifted_q / dim.weight_q) / QUANT_SCALE
    # Exact integer numerator W*S2 - S1^2 prevents catastrophic cancellation on huge offsets.
    var_numerator = dim.weight_q * dim.sum_sq_shifted_q - dim.sum_shifted_q * dim.sum_shifted_q
    if var_numerator <= 0:
        return mean_val, 0.0
    var_val = (var_numerator / (dim.weight_q * dim.weight_q)) / (QUANT_SCALE * QUANT_SCALE)
    return mean_val, math.sqrt(var_val)


class WindSlopeNormalizer:
    """Computes cancellation-safe shifted moments and stabilizes extreme downdraft scores."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self._config = config or NormalizationConfig()
        self._config.validate()

    @property
    def config(self) -> NormalizationConfig:
        return self._config

    def summarize_records(self, records: Iterable[SanitizedSiteRecord]) -> SectorMomentState:
        """Accumulate exact re-anchored centered moments from active landing-zone records."""
        active_list = [rec for rec in records if rec.active_mask == 1 and rec.effective_weight > 0.0]
        if not active_list:
            return _empty_moment_state()

        dim_states: list[MomentDimensionState] = []
        for axis in range(FEATURE_COUNT):
            q_vals = [_quantize(rec.features[axis]) for rec in active_list]
            anchor_q = min(q_vals)
            w_total = s1 = s2 = 0
            for rec, qx in zip(active_list, q_vals):
                qw = _quantize(rec.effective_weight)
                if qw <= 0:
                    continue
                dq = qx - anchor_q
                w_total += qw
                s1 += qw * dq
                s2 += qw * dq * dq
            dim_states.append(MomentDimensionState(w_total, anchor_q, s1, s2))
        return self._finalize_state(len(active_list), tuple(dim_states))  # type: ignore[arg-type]

    def merge_states(self, states: Sequence[SectorMomentState]) -> SectorMomentState:
        """Associatively and commutatively merge multiple sector moment states."""
        non_empty = [st for st in states if not st.is_empty and st.active_count > 0]
        if not non_empty:
            return _empty_moment_state()
        merged_dims: list[MomentDimensionState] = []
        for axis in range(FEATURE_COUNT):
            acc = MomentDimensionState.empty()
            for st in non_empty:
                acc = _merge_two_dims(acc, st.dims[axis])
            merged_dims.append(acc)
        return self._finalize_state(sum(st.active_count for st in non_empty), tuple(merged_dims))  # type: ignore[arg-type]

    def _finalize_state(
        self,
        active_count: int,
        dims: tuple[MomentDimensionState, MomentDimensionState, MomentDimensionState, MomentDimensionState],
    ) -> SectorMomentState:
        means_list, stds_list, scales_list, collapsed = [], [], [], []
        for axis in range(FEATURE_COUNT):
            mean_v, std_v = _dim_mean_and_std(dims[axis])
            means_list.append(mean_v)
            stds_list.append(std_v)
            if std_v < self._config.variance_floor:
                scales_list.append(1.0)
                collapsed.append(FEATURE_NAMES[axis])
            else:
                scales_list.append(std_v)
        return SectorMomentState(
            active_count,
            dims[0].weight_q,
            dims,
            tuple(means_list),  # type: ignore[arg-type]
            tuple(stds_list),  # type: ignore[arg-type]
            tuple(scales_list),  # type: ignore[arg-type]
            tuple(collapsed),
            dims[0].weight_q <= 0,
        )

    def safe_downdraft_weights(self, raw_logits: Sequence[float]) -> tuple[float, ...]:
        """Compute overflow/underflow-safe confidence weights via max-shifted exponentials."""
        if not raw_logits:
            return ()
        scaled = [val / self._config.downdraft_temperature for val in raw_logits]
        peak = max(scaled)
        shifted_exp = [math.exp(max(val - peak, -700.0)) for val in scaled]
        denom = math.fsum(shifted_exp)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(raw_logits)
            return tuple(uniform for _ in raw_logits)
        return tuple(ev / denom for ev in shifted_exp)

    def safe_downdraft_probability(self, raw_logit: float) -> float:
        """Overflow/underflow-safe logistic probability for a single site's downdraft margin."""
        scaled = raw_logit / self._config.downdraft_temperature
        if scaled >= 0.0:
            ex = math.exp(max(-scaled, -700.0))
            return 1.0 / (1.0 + ex)
        ex = math.exp(max(scaled, -700.0))
        return ex / (1.0 + ex)

    def standardize_records(
        self, records: Sequence[SanitizedSiteRecord], state: SectorMomentState
    ) -> tuple[NormalizedSiteFeatures, ...]:
        """Standardize site telemetry using sector moments while preserving zeroed masks."""
        bound = self._config.z_clip_bound
        results: list[NormalizedSiteFeatures] = []
        for rec in records:
            if rec.active_mask == 0 or state.is_empty:
                results.append(
                    NormalizedSiteFeatures(
                        rec.canonical_key, rec.site_id, rec.sector_id, rec.captured_at_s,
                        (0.0, 0.0, 0.0, 0.0), 0.0, 0.0, rec.wire_proximity_m, rec.dust_index,
                        rec.label_suitability, 0.0, 0, rec.mask_reason or "empty_sector", rec.policy_epoch,
                    )
                )
                continue
            z_vals = [
                max(-bound, min(bound, (rec.features[axis] - state.means[axis]) / state.safe_scales[axis]))
                for axis in range(FEATURE_COUNT)
            ]
            z_tuple = (z_vals[0], z_vals[1], z_vals[2], z_vals[3])
            z_norm = math.sqrt(math.fsum(v * v for v in z_tuple))
            downdraft_conf = self.safe_downdraft_probability(2.0 - (rec.features[2] * 0.12 + rec.features[0] * 0.18))
            results.append(
                NormalizedSiteFeatures(
                    rec.canonical_key, rec.site_id, rec.sector_id, rec.captured_at_s,
                    z_tuple, z_norm, downdraft_conf, rec.wire_proximity_m, rec.dust_index,
                    rec.label_suitability, rec.effective_weight, 1, "", rec.policy_epoch,
                )
            )
        return tuple(results)

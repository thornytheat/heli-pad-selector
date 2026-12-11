"""Micro-batch gradient accumulation, L2 norm cap, wave decay, and epoch fencing."""

from __future__ import annotations

import math
from typing import Sequence

from heli_pad_selector.dispatch_grad_acc.contracts import (
    GradientFenceError,
    GradientStepResult,
    GradScheduleConfig,
    MicroGradAccumulator,
    RankingModelSnapshot,
)
from heli_pad_selector.rotor_hazard_gate.contracts import GatedSiteRecord
from heli_pad_selector.sector_shard_fold.contracts import MICRO_SCALE


def _safe_sigmoid(val: float) -> float:
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(max(-val, -700.0)))
    ex = math.exp(max(val, -700.0))
    return ex / (1.0 + ex)


def _to_micro(val: float) -> int:
    return int(round(val * MICRO_SCALE))


class DispatchGradientAccumulator:
    """Accumulates exact micro-batch ranking gradients with wave-level L2 clipping."""

    def __init__(self, config: GradScheduleConfig | None = None) -> None:
        self._config = config or GradScheduleConfig()
        self._config.validate()

    @property
    def config(self) -> GradScheduleConfig:
        return self._config

    def learning_rate_for_wave(self, wave_index: int) -> float:
        """Compute deterministic inverse-time sortie-wave decayed step size."""
        if wave_index < 0:
            raise ValueError("wave_index must be >= 0")
        decayed = self._config.base_lr / (1.0 + self._config.decay_rate * wave_index)
        return max(self._config.min_lr, decayed)

    def empty_accumulator(self, snapshot: RankingModelSnapshot) -> MicroGradAccumulator:
        """Create an empty gradient accumulator stamped with model version and policy epoch."""
        return MicroGradAccumulator(
            base_version_id=snapshot.version_id,
            policy_epoch=snapshot.policy_epoch,
            active_count=0,
            weight_sum_micro=0,
            grad_w_micro=(0, 0, 0, 0),
            grad_b_micro=0,
            loss_sum_micro=0,
            accumulated_keys=(),
        )

    def accumulate_micro_batch(
        self,
        snapshot: RankingModelSnapshot,
        records: Sequence[GatedSiteRecord],
        prior: MicroGradAccumulator | None = None,
    ) -> MicroGradAccumulator:
        """Accumulate exact integer micro-unit gradients over a slice of gated records."""
        base = prior if prior is not None else self.empty_accumulator(snapshot)
        if base.base_version_id != snapshot.version_id or base.policy_epoch != snapshot.policy_epoch:
            raise GradientFenceError(
                f"Accumulator fence ({base.base_version_id}, epoch={base.policy_epoch}) "
                f"does not match snapshot ({snapshot.version_id}, epoch={snapshot.policy_epoch})"
            )

        gw = list(base.grad_w_micro)
        gb = base.grad_b_micro
        w_sum = base.weight_sum_micro
        loss_sum = base.loss_sum_micro
        active = base.active_count
        seen = set(base.accumulated_keys)

        for rec in records:
            if rec.active_mask == 0 or rec.quarantined or rec.gated_weight <= 0.0:
                continue
            if rec.policy_epoch < snapshot.policy_epoch:
                raise GradientFenceError(
                    f"Record {rec.site_id} policy epoch {rec.policy_epoch} < {snapshot.policy_epoch}"
                )
            if rec.canonical_key in seen:
                continue
            weight_micro = _to_micro(rec.gated_weight)
            if weight_micro <= 0:
                continue

            linear = math.fsum(w * z for w, z in zip(snapshot.weights, rec.standardized)) + snapshot.bias
            pred = _safe_sigmoid(linear)
            err = pred - rec.label_suitability
            sample_w = weight_micro / MICRO_SCALE

            for axis in range(4):
                gw[axis] += _to_micro(err * rec.standardized[axis] * sample_w)
            gb += _to_micro(err * sample_w)
            loss_sum += _to_micro(0.5 * err * err * sample_w)
            w_sum += weight_micro
            active += 1
            seen.add(rec.canonical_key)

        return MicroGradAccumulator(
            base_version_id=snapshot.version_id,
            policy_epoch=snapshot.policy_epoch,
            active_count=active,
            weight_sum_micro=w_sum,
            grad_w_micro=(gw[0], gw[1], gw[2], gw[3]),
            grad_b_micro=gb,
            loss_sum_micro=loss_sum,
            accumulated_keys=tuple(sorted(seen)),
        )

    def merge_accumulators(
        self, accumulators: Sequence[MicroGradAccumulator]
    ) -> MicroGradAccumulator:
        """Commutatively merge disjoint micro-batch accumulators from the same wave fence."""
        if not accumulators:
            raise GradientFenceError("Cannot merge empty accumulator list")
        ref_ver = accumulators[0].base_version_id
        ref_epoch = accumulators[0].policy_epoch
        gw = [0, 0, 0, 0]
        gb = 0
        w_sum = 0
        loss_sum = 0
        active = 0
        keys: set[str] = set()

        for acc in accumulators:
            if acc.base_version_id != ref_ver or acc.policy_epoch != ref_epoch:
                raise GradientFenceError(
                    f"Cannot merge mismatched fences: ({acc.base_version_id}, {acc.policy_epoch}) "
                    f"vs ({ref_ver}, {ref_epoch})"
                )
            overlap = keys.intersection(acc.accumulated_keys)
            if overlap:
                raise GradientFenceError(f"Duplicate site key detected during merge: {sorted(overlap)[0]}")
            for axis in range(4):
                gw[axis] += acc.grad_w_micro[axis]
            gb += acc.grad_b_micro
            w_sum += acc.weight_sum_micro
            loss_sum += acc.loss_sum_micro
            active += acc.active_count
            keys.update(acc.accumulated_keys)

        return MicroGradAccumulator(
            base_version_id=ref_ver,
            policy_epoch=ref_epoch,
            active_count=active,
            weight_sum_micro=w_sum,
            grad_w_micro=(gw[0], gw[1], gw[2], gw[3]),
            grad_b_micro=gb,
            loss_sum_micro=loss_sum,
            accumulated_keys=tuple(sorted(keys)),
        )

    def apply_accumulated_step(
        self,
        current_snapshot: RankingModelSnapshot,
        accumulator: MicroGradAccumulator,
        next_version_id: int | None = None,
    ) -> GradientStepResult:
        """Apply wave-level L2-clipped gradient step if version and policy epoch fences hold."""
        if accumulator.base_version_id != current_snapshot.version_id:
            raise GradientFenceError(
                f"Stale gradient base_version_id {accumulator.base_version_id} != active {current_snapshot.version_id}"
            )
        if accumulator.policy_epoch != current_snapshot.policy_epoch:
            raise GradientFenceError(
                f"Stale gradient policy_epoch {accumulator.policy_epoch} != active {current_snapshot.policy_epoch}"
            )

        lr = self.learning_rate_for_wave(current_snapshot.wave_index)
        target_ver = next_version_id if next_version_id is not None else current_snapshot.version_id + 1
        if accumulator.active_count == 0 or accumulator.weight_sum_micro <= 0:
            unchanged = RankingModelSnapshot(
                version_id=target_ver,
                policy_epoch=current_snapshot.policy_epoch,
                wave_index=current_snapshot.wave_index,
                weights=current_snapshot.weights,
                bias=current_snapshot.bias,
            )
            return GradientStepResult(
                new_snapshot=unchanged,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=lr,
                mean_loss=0.0,
                applied_count=0,
                grad_w_micro=accumulator.grad_w_micro,
                grad_b_micro=accumulator.grad_b_micro,
            )

        denom = float(accumulator.weight_sum_micro)
        mean_gw = [
            (accumulator.grad_w_micro[a] / denom) + self._config.l2_reg * current_snapshot.weights[a]
            for a in range(4)
        ]
        mean_gb = accumulator.grad_b_micro / denom
        raw_norm = math.sqrt(math.fsum(v * v for v in mean_gw) + mean_gb * mean_gb)
        was_clipped = raw_norm > self._config.max_grad_norm and raw_norm > 0.0
        scale = (self._config.max_grad_norm / raw_norm) if was_clipped else 1.0
        clipped_gw = [v * scale for v in mean_gw]
        clipped_gb = mean_gb * scale
        clipped_norm = math.sqrt(math.fsum(v * v for v in clipped_gw) + clipped_gb * clipped_gb)

        new_weights = tuple(current_snapshot.weights[a] - lr * clipped_gw[a] for a in range(4))
        updated_snap = RankingModelSnapshot(
            version_id=target_ver,
            policy_epoch=current_snapshot.policy_epoch,
            wave_index=current_snapshot.wave_index + 1,
            weights=new_weights,  # type: ignore[arg-type]
            bias=current_snapshot.bias - lr * clipped_gb,
        )
        return GradientStepResult(
            new_snapshot=updated_snap,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            mean_loss=accumulator.loss_sum_micro / denom,
            applied_count=accumulator.active_count,
            grad_w_micro=accumulator.grad_w_micro,
            grad_b_micro=accumulator.grad_b_micro,
        )

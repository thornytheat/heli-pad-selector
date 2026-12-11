"""Exact 1e9 micro-unit commutative sector folding, ranking, and late-site retraction."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from heli_pad_selector.rotor_hazard_gate.contracts import GatedSiteRecord
from heli_pad_selector.sector_shard_fold.contracts import (
    MICRO_SCALE,
    SectorAccumulatorState,
    SectorFoldError,
    SiteRankingEntry,
)


def _to_micro(value: float) -> int:
    return int(round(value * MICRO_SCALE))


def _compute_active_digest(
    policy_epoch: int,
    active_count: int,
    total_weight_micro: int,
    weighted_score_sum_micro: int,
    weighted_feature_sums_micro: tuple[int, int, int, int],
    site_scores_micro: dict[str, int],
    site_weights_micro: dict[str, int],
) -> str:
    payload = {
        "policy_epoch": policy_epoch,
        "active_count": active_count,
        "total_weight_micro": total_weight_micro,
        "weighted_score_sum_micro": weighted_score_sum_micro,
        "weighted_feature_sums_micro": list(weighted_feature_sums_micro),
        "site_scores_micro": [[k, site_scores_micro[k]] for k in sorted(site_scores_micro)],
        "site_weights_micro": [[k, site_weights_micro[k]] for k in sorted(site_weights_micro)],
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


class SectorShardFolder:
    """Folds gated landing-zone records in exact integer micro-units across sectors."""

    def __init__(self, risk_penalty_coeff: float = 0.35) -> None:
        self._risk_penalty_coeff = float(risk_penalty_coeff)

    def empty_state(self, policy_epoch: int) -> SectorAccumulatorState:
        """Create an empty sector accumulator pinned to a safety-policy epoch."""
        if policy_epoch < 1:
            raise SectorFoldError("policy_epoch must be >= 1")
        digest = _compute_active_digest(policy_epoch, 0, 0, 0, (0, 0, 0, 0), {}, {})
        return SectorAccumulatorState(policy_epoch, 0, 0, 0, (0, 0, 0, 0), state_digest=digest)

    def score_record_micro(
        self,
        record: GatedSiteRecord,
        weights: tuple[float, float, float, float],
        bias: float,
    ) -> tuple[int, int, tuple[int, int, int, int]]:
        """Compute exact 1e9 micro-unit site ranking score, weight, and feature contributions."""
        w_micro = [_to_micro(val) for val in weights]
        z_micro = [_to_micro(val) for val in record.standardized]
        dot_micro = sum((wm * zm) // MICRO_SCALE for wm, zm in zip(w_micro, z_micro))
        score_micro = dot_micro + _to_micro(bias) - _to_micro(self._risk_penalty_coeff * record.risk_score)
        weight_micro = _to_micro(record.gated_weight)
        feat_contribs = tuple((zm * weight_micro) // MICRO_SCALE for zm in z_micro)
        return score_micro, weight_micro, feat_contribs  # type: ignore[return-value]

    def fold_records(
        self,
        records: Sequence[GatedSiteRecord],
        weights: tuple[float, float, float, float],
        bias: float,
        policy_epoch: int,
    ) -> SectorAccumulatorState:
        """Fold a slice of gated records into an exact micro-unit sector accumulator."""
        if policy_epoch < 1:
            raise SectorFoldError("policy_epoch must be >= 1")
        site_scores: dict[str, int] = {}
        site_weights: dict[str, int] = {}
        site_feats: dict[str, tuple[int, int, int, int]] = {}
        site_meta: dict[str, tuple[str, str, float]] = {}

        for rec in records:
            if rec.active_mask == 0 or rec.quarantined or rec.gated_weight <= 0.0:
                continue
            if rec.policy_epoch < policy_epoch:
                raise SectorFoldError(f"Refusing stale record {rec.site_id} epoch {rec.policy_epoch} < {policy_epoch}")
            if rec.canonical_key in site_scores:
                continue
            score_micro, weight_micro, feat_contribs = self.score_record_micro(rec, weights, bias)
            if weight_micro <= 0:
                continue
            site_scores[rec.canonical_key] = score_micro
            site_weights[rec.canonical_key] = weight_micro
            site_feats[rec.canonical_key] = feat_contribs
            site_meta[rec.canonical_key] = (rec.site_id, rec.sector_id, rec.risk_score)

        return self._rebuild_from_maps(policy_epoch, site_scores, site_weights, site_feats, site_meta, ())

    def merge_states(self, states: Sequence[SectorAccumulatorState]) -> SectorAccumulatorState:
        """Commutatively and associatively merge multiple sector accumulators."""
        if not states:
            raise SectorFoldError("Cannot merge empty sequence of sector states")
        target_epoch = states[0].policy_epoch
        merged_scores: dict[str, int] = {}
        merged_weights: dict[str, int] = {}
        merged_feats: dict[str, tuple[int, int, int, int]] = {}
        merged_meta: dict[str, tuple[str, str, float]] = {}
        merged_retracted: set[str] = set()

        for st in states:
            if st.policy_epoch != target_epoch:
                raise SectorFoldError(f"Epoch mismatch during merge: {st.policy_epoch} != {target_epoch}")
            merged_retracted.update(st.retracted_keys)
            for key, s_val in st.site_scores_micro.items():
                if key in merged_scores:
                    if merged_scores[key] != s_val or merged_weights[key] != st.site_weights_micro[key]:
                        raise SectorFoldError(f"Conflicting duplicate site key {key} during fold merge")
                    continue
                merged_scores[key] = s_val
                merged_weights[key] = st.site_weights_micro[key]
                merged_feats[key] = st.site_feature_contribs_micro[key]
                merged_meta[key] = st.site_meta[key]

        return self._rebuild_from_maps(
            target_epoch, merged_scores, merged_weights, merged_feats, merged_meta, tuple(sorted(merged_retracted))
        )

    def retract_sites(
        self, state: SectorAccumulatorState, site_ids_or_keys: Sequence[str]
    ) -> SectorAccumulatorState:
        """Exactly subtract late-invalidated landing zones so state matches never ingesting them."""
        targets = set(site_ids_or_keys)
        if not targets:
            return state
        kept_scores, kept_weights, kept_feats, kept_meta = {}, {}, {}, {}
        retracted = set(state.retracted_keys)
        for key, score_micro in state.site_scores_micro.items():
            if key in targets or state.site_meta[key][0] in targets:
                retracted.add(key)
                continue
            kept_scores[key] = score_micro
            kept_weights[key] = state.site_weights_micro[key]
            kept_feats[key] = state.site_feature_contribs_micro[key]
            kept_meta[key] = state.site_meta[key]
        return self._rebuild_from_maps(
            state.policy_epoch, kept_scores, kept_weights, kept_feats, kept_meta, tuple(sorted(retracted))
        )

    def _rebuild_from_maps(
        self,
        policy_epoch: int,
        site_scores: dict[str, int],
        site_weights: dict[str, int],
        site_feats: dict[str, tuple[int, int, int, int]],
        site_meta: dict[str, tuple[str, str, float]],
        retracted_keys: tuple[str, ...],
    ) -> SectorAccumulatorState:
        total_w = 0
        weighted_score_sum = 0
        feat_sums = [0, 0, 0, 0]
        sector_weights: dict[str, int] = {}
        for key in sorted(site_scores):
            s_micro, w_micro = site_scores[key], site_weights[key]
            f_contribs = site_feats[key]
            sector_id = site_meta[key][1]
            total_w += w_micro
            weighted_score_sum += (s_micro * w_micro) // MICRO_SCALE
            for axis in range(4):
                feat_sums[axis] += f_contribs[axis]
            sector_weights[sector_id] = sector_weights.get(sector_id, 0) + w_micro
        feat_tuple = (feat_sums[0], feat_sums[1], feat_sums[2], feat_sums[3])
        digest = _compute_active_digest(
            policy_epoch, len(site_scores), total_w, weighted_score_sum, feat_tuple, site_scores, site_weights
        )
        return SectorAccumulatorState(
            policy_epoch, len(site_scores), total_w, weighted_score_sum, feat_tuple,
            dict(sorted(site_scores.items())), dict(sorted(site_weights.items())),
            dict(sorted(site_feats.items())), dict(sorted(site_meta.items())),
            dict(sorted(sector_weights.items())), retracted_keys, digest,
        )

    def rank_sites(self, state: SectorAccumulatorState) -> tuple[SiteRankingEntry, ...]:
        """Produce deterministic descending landing-zone rankings with tie breaking."""
        entries = [
            SiteRankingEntry(
                key, state.site_meta[key][0], state.site_meta[key][1], score_micro,
                score_micro / MICRO_SCALE, state.site_weights_micro[key], state.site_meta[key][2], state.policy_epoch,
            )
            for key, score_micro in state.site_scores_micro.items()
        ]
        entries.sort(key=lambda item: (-item.score_micro, item.site_id, item.sector_id, item.canonical_key))
        return tuple(entries)

    def serialize_state(self, state: SectorAccumulatorState) -> dict[str, Any]:
        """Convert accumulator state to a JSON-safe dictionary for WAL persistence."""
        return {
            "policy_epoch": state.policy_epoch,
            "site_scores_micro": state.site_scores_micro,
            "site_weights_micro": state.site_weights_micro,
            "site_feature_contribs_micro": {k: list(v) for k, v in state.site_feature_contribs_micro.items()},
            "site_meta": {k: list(v) for k, v in state.site_meta.items()},
            "retracted_keys": list(state.retracted_keys),
        }

    def deserialize_state(self, payload: dict[str, Any]) -> SectorAccumulatorState:
        """Restore exact accumulator state from serialized JSON dictionary."""
        feats = {k: (int(v[0]), int(v[1]), int(v[2]), int(v[3])) for k, v in payload["site_feature_contribs_micro"].items()}
        meta = {k: (str(v[0]), str(v[1]), float(v[2])) for k, v in payload["site_meta"].items()}
        return self._rebuild_from_maps(
            int(payload["policy_epoch"]),
            {k: int(v) for k, v in payload["site_scores_micro"].items()},
            {k: int(v) for k, v in payload["site_weights_micro"].items()},
            feats, meta, tuple(payload.get("retracted_keys", ())),
        )

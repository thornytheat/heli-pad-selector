"""Rotor wire-strike/brownout attenuation, extreme risk scaling, and epoch fencing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

from heli_pad_selector.rotor_hazard_gate.contracts import (
    GatedSiteRecord,
    HazardGateBatchReport,
    HazardGatePolicy,
    HazardHoldRecord,
    PadConflictVerdict,
    StalePolicyEpochError,
)
from heli_pad_selector.wind_slope_norm.contracts import NormalizedSiteFeatures

if TYPE_CHECKING:
    from heli_pad_selector.sortie_site_in.contracts import PadReportFact


def _bounded_logistic(logit: float) -> float:
    """Compute overflow/underflow-safe logistic probability on extreme logits."""
    if not math.isfinite(logit):
        return 1.0 if logit > 0.0 else 0.0
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(max(-logit, -700.0)))
    ex = math.exp(max(logit, -700.0))
    return ex / (1.0 + ex)


class RotorHazardGate:
    """Attenuates or quarantines high-risk landing zones and blocks stale policy epochs."""

    def __init__(self, policy: HazardGatePolicy | None = None) -> None:
        self._policy = policy or HazardGatePolicy()
        self._policy.validate()

    @property
    def policy(self) -> HazardGatePolicy:
        return self._policy

    def advance_policy_epoch(self, new_epoch: int) -> HazardGatePolicy:
        """Monotonically advance active safety-policy epoch after a checkpoint rollback."""
        if new_epoch < self._policy.active_policy_epoch:
            raise StalePolicyEpochError(
                f"Cannot regress policy epoch from {self._policy.active_policy_epoch} to {new_epoch}"
            )
        pol = self._policy
        self._policy = HazardGatePolicy(
            active_policy_epoch=new_epoch,
            min_wire_clearance_m=pol.min_wire_clearance_m,
            warn_wire_clearance_m=pol.warn_wire_clearance_m,
            max_dust_index=pol.max_dust_index,
            warn_dust_index=pol.warn_dust_index,
            quarantine_z_norm=pol.quarantine_z_norm,
            attenuation_z_norm=pol.attenuation_z_norm,
            min_attenuation_factor=pol.min_attenuation_factor,
            strict_epoch_fence=pol.strict_epoch_fence,
        )
        return self._policy

    def normalize_extreme_risk_scores(
        self, raw_scores: Sequence[float], temperature: float = 1.0
    ) -> tuple[float, ...]:
        """Normalize arbitrary extreme hazard scores in shifted log-exponential space."""
        if not raw_scores:
            return ()
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        scaled = [float(score) / temperature for score in raw_scores]
        peak = max(scaled)
        shifted_weights = [math.exp(max(val - peak, -700.0)) for val in scaled]
        total = math.fsum(shifted_weights)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(raw_scores)
            return tuple(uniform for _ in raw_scores)
        return tuple(w / total for w in shifted_weights)

    def compute_raw_risk_logit(
        self, wire_proximity_m: float, dust_index: float, z_norm: float = 0.0
    ) -> float:
        """Deterministic hazard logit from raw wire/dust readings and terrain anomaly."""
        pol = self._policy
        wire_deficit = max(0.0, pol.warn_wire_clearance_m - wire_proximity_m)
        wire_term = wire_deficit / max(pol.min_wire_clearance_m, 1.0)
        dust_term = max(0.0, dust_index - pol.warn_dust_index) * 8.0
        z_term = max(0.0, z_norm - pol.attenuation_z_norm) * 1.4
        return -2.2 + wire_term * 1.8 + dust_term + z_term

    def compute_site_risk_logit(self, item: NormalizedSiteFeatures) -> float:
        """Compute deterministic raw rotor hazard logit from wire, dust, and terrain anomaly."""
        return self.compute_raw_risk_logit(item.wire_proximity_m, item.dust_index, item.z_norm)

    def detect_pad_conflict(
        self,
        site_id: str,
        sector_id: str,
        facts: Sequence["PadReportFact"],
        policy_epoch: int | None = None,
    ) -> PadConflictVerdict:
        """Detect contradictory concurrent re-measurements of one physical helipad.

        Contradiction is declared only when reports disagree on the safety-critical
        quarantine posture under the active policy: one active report breaches the
        wire/dust isolation threshold while another clears it, or an obstructed
        report coexists with an unobstructed one.  The conservative (closest wire,
        heaviest dust) reading drives the recorded risk score so an unresolved
        conflict can never be released as safe.
        """
        pol = self._policy
        active_predicate = lambda fact: fact.active_mask == 1 and not fact.mask_reason
        active_facts = [fact for fact in facts if active_predicate(fact)]
        masked_facts = [fact for fact in facts if not active_predicate(fact)]

        reasons: list[str] = []
        wire_breach = [
            fact for fact in active_facts if fact.wire_proximity_m < pol.min_wire_clearance_m
        ]
        wire_clear = [
            fact for fact in active_facts if fact.wire_proximity_m >= pol.min_wire_clearance_m
        ]
        if wire_breach and wire_clear:
            reasons.append("wire_strike_clearance")
        dust_breach = [fact for fact in active_facts if fact.dust_index > pol.max_dust_index]
        dust_clear = [fact for fact in active_facts if fact.dust_index <= pol.max_dust_index]
        if dust_breach and dust_clear:
            reasons.append("severe_brownout_dust")
        # Warning-band disagreement: one reading already forces attenuation while
        # another is fully clear, so the true risk posture stays unresolved.
        wire_warned = [
            fact for fact in active_facts
            if pol.min_wire_clearance_m <= fact.wire_proximity_m < pol.warn_wire_clearance_m
        ]
        wire_fully_clear = [
            fact for fact in active_facts if fact.wire_proximity_m >= pol.warn_wire_clearance_m
        ]
        if wire_warned and wire_fully_clear and "wire_strike_clearance" not in reasons:
            reasons.append("wire_warning_disagreement")
        dust_warned = [
            fact for fact in active_facts
            if pol.warn_dust_index < fact.dust_index <= pol.max_dust_index
        ]
        dust_fully_clear = [
            fact for fact in active_facts if fact.dust_index <= pol.warn_dust_index
        ]
        if dust_warned and dust_fully_clear and "severe_brownout_dust" not in reasons:
            reasons.append("dust_warning_disagreement")
        obstruction_contradiction = any(
            "obstructed" in fact.mask_reason for fact in masked_facts
        ) and bool(active_facts)
        if obstruction_contradiction:
            reasons.append("obstruction_status")

        conservative_wire = min(
            (fact.wire_proximity_m for fact in facts), default=pol.warn_wire_clearance_m
        )
        conservative_dust = max((fact.dust_index for fact in facts), default=0.0)
        worst_logit = max(
            (self.compute_raw_risk_logit(fact.wire_proximity_m, fact.dust_index) for fact in facts),
            default=self.compute_raw_risk_logit(conservative_wire, conservative_dust),
        )
        risk_score = _bounded_logistic(worst_logit)
        latest_ts = max((fact.captured_at_s for fact in facts), default=0)
        return PadConflictVerdict(
            site_id=site_id,
            sector_id=sector_id,
            is_conflict=bool(reasons) and len(facts) > 1,
            reasons=tuple(reasons),
            conservative_wire_m=float(conservative_wire),
            conservative_dust_index=float(conservative_dust),
            risk_score=risk_score,
            latest_captured_at_s=int(latest_ts),
            report_count=len(facts),
        )

    def evaluate_batch(
        self, items: Sequence[NormalizedSiteFeatures], batch_policy_epoch: int | None = None
    ) -> HazardGateBatchReport:
        """Evaluate every landing-zone candidate against wire, brownout, and epoch fences."""
        active_epoch = self._policy.active_policy_epoch
        if batch_policy_epoch is not None and batch_policy_epoch < active_epoch:
            if self._policy.strict_epoch_fence:
                raise StalePolicyEpochError(
                    f"Batch policy epoch {batch_policy_epoch} precedes active epoch {active_epoch}"
                )

        gated: list[GatedSiteRecord] = []
        holds: list[HazardHoldRecord] = []
        attenuated_count = 0
        quarantined_count = 0
        stale_rejected_count = 0

        for item in items:
            if item.active_mask == 0:
                gated.append(self._pass_masked(item))
                continue
            if item.policy_epoch < active_epoch:
                if self._policy.strict_epoch_fence:
                    raise StalePolicyEpochError(
                        f"Site {item.site_id} epoch {item.policy_epoch} < active epoch {active_epoch}"
                    )
                stale_rejected_count += 1
                gated.append(self._quarantine_record(item, 1.0, "stale_policy_epoch"))
                holds.append(
                    HazardHoldRecord(
                        item.site_id,
                        item.sector_id,
                        "stale_policy_epoch",
                        1.0,
                        item.policy_epoch,
                        item.captured_at_s,
                    )
                )
                continue

            risk_score = _bounded_logistic(self.compute_site_risk_logit(item))
            quarantine_reason = self._check_quarantine(item)
            if quarantine_reason:
                quarantined_count += 1
                gated.append(self._quarantine_record(item, risk_score, quarantine_reason))
                holds.append(
                    HazardHoldRecord(
                        item.site_id,
                        item.sector_id,
                        quarantine_reason,
                        risk_score,
                        item.policy_epoch,
                        item.captured_at_s,
                    )
                )
                continue

            factor = self._compute_attenuation(item)
            if factor < 1.0:
                attenuated_count += 1
            effective = item.effective_weight * factor * max(0.1, item.downdraft_confidence)
            gated.append(
                GatedSiteRecord(
                    canonical_key=item.canonical_key,
                    site_id=item.site_id,
                    sector_id=item.sector_id,
                    captured_at_s=item.captured_at_s,
                    standardized=item.standardized,
                    downdraft_confidence=item.downdraft_confidence,
                    label_suitability=item.label_suitability,
                    base_weight=item.effective_weight,
                    attenuation_factor=factor,
                    gated_weight=effective,
                    risk_score=risk_score,
                    quarantined=False,
                    active_mask=1,
                    hold_reason="",
                    policy_epoch=item.policy_epoch,
                )
            )

        return HazardGateBatchReport(
            policy_epoch=active_epoch,
            gated_records=tuple(gated),
            holds=tuple(holds),
            attenuated_count=attenuated_count,
            quarantined_count=quarantined_count,
            stale_rejected_count=stale_rejected_count,
        )

    def summarize_sector_hazards(self, report: HazardGateBatchReport) -> dict[str, dict[str, int]]:
        """Aggregate per-sector counts of active, attenuated, and quarantined sites."""
        summary: dict[str, dict[str, int]] = {}
        for rec in report.gated_records:
            bucket = summary.setdefault(rec.sector_id, {"active": 0, "attenuated": 0, "quarantined": 0})
            if rec.quarantined:
                bucket["quarantined"] += 1
            elif rec.active_mask == 1:
                bucket["active"] += 1
                if rec.attenuation_factor < 1.0:
                    bucket["attenuated"] += 1
        return dict(sorted(summary.items()))

    def _check_quarantine(self, item: NormalizedSiteFeatures) -> str:
        reasons: list[str] = []
        if item.wire_proximity_m < self._policy.min_wire_clearance_m:
            reasons.append("wire_strike_clearance")
        if item.dust_index > self._policy.max_dust_index:
            reasons.append("severe_brownout_dust")
        if item.z_norm > self._policy.quarantine_z_norm:
            reasons.append("extreme_terrain_outlier")
        return "+".join(reasons)

    def _compute_attenuation(self, item: NormalizedSiteFeatures) -> float:
        factor = 1.0
        pol = self._policy
        if item.wire_proximity_m < pol.warn_wire_clearance_m:
            span = max(pol.warn_wire_clearance_m - pol.min_wire_clearance_m, 1e-6)
            wire_ratio = (item.wire_proximity_m - pol.min_wire_clearance_m) / span
            factor = min(factor, pol.min_attenuation_factor + (1.0 - pol.min_attenuation_factor) * wire_ratio)
        if item.dust_index > pol.warn_dust_index:
            span = max(pol.max_dust_index - pol.warn_dust_index, 1e-6)
            dust_ratio = (pol.max_dust_index - item.dust_index) / span
            factor = min(factor, pol.min_attenuation_factor + (1.0 - pol.min_attenuation_factor) * dust_ratio)
        if item.z_norm > pol.attenuation_z_norm:
            span = max(pol.quarantine_z_norm - pol.attenuation_z_norm, 1e-6)
            z_ratio = (pol.quarantine_z_norm - item.z_norm) / span
            factor = min(factor, pol.min_attenuation_factor + (1.0 - pol.min_attenuation_factor) * z_ratio)
        return max(pol.min_attenuation_factor, min(1.0, factor))

    def _pass_masked(self, item: NormalizedSiteFeatures) -> GatedSiteRecord:
        return GatedSiteRecord(
            item.canonical_key, item.site_id, item.sector_id, item.captured_at_s,
            (0.0, 0.0, 0.0, 0.0), 0.0, item.label_suitability, 0.0, 0.0, 0.0, 0.0,
            False, 0, item.mask_reason, item.policy_epoch,
        )

    def _quarantine_record(self, item: NormalizedSiteFeatures, risk_score: float, reason: str) -> GatedSiteRecord:
        return GatedSiteRecord(
            item.canonical_key, item.site_id, item.sector_id, item.captured_at_s,
            item.standardized, item.downdraft_confidence, item.label_suitability,
            item.effective_weight, 0.0, 0.0, risk_score, True, 0, reason, item.policy_epoch,
        )

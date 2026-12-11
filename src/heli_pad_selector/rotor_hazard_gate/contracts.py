"""Data contracts for helicopter rotor hazard gating and policy epoch fencing."""

from __future__ import annotations

from dataclasses import dataclass


class StalePolicyEpochError(RuntimeError):
    """Raised when an incoming site batch carries a superseded safety-policy epoch."""


@dataclass(frozen=True)
class HazardGatePolicy:
    """Thresholds governing wire-strike, brownout, and terrain anomaly gating."""

    active_policy_epoch: int = 1
    min_wire_clearance_m: float = 35.0
    warn_wire_clearance_m: float = 95.0
    max_dust_index: float = 0.80
    warn_dust_index: float = 0.50
    quarantine_z_norm: float = 5.5
    attenuation_z_norm: float = 2.8
    min_attenuation_factor: float = 0.25
    strict_epoch_fence: bool = True

    def validate(self) -> None:
        if self.active_policy_epoch < 1:
            raise ValueError("active_policy_epoch must be >= 1")
        if self.min_wire_clearance_m <= 0.0 or self.warn_wire_clearance_m < self.min_wire_clearance_m:
            raise ValueError("Invalid wire clearance thresholds")
        if not (0.0 < self.warn_dust_index <= self.max_dust_index <= 1.0):
            raise ValueError("Invalid dust index thresholds")
        if self.attenuation_z_norm <= 0.0 or self.quarantine_z_norm < self.attenuation_z_norm:
            raise ValueError("Invalid z-norm hazard thresholds")
        if not (0.0 < self.min_attenuation_factor <= 1.0):
            raise ValueError("min_attenuation_factor must be in (0, 1]")


@dataclass(frozen=True)
class HazardHoldRecord:
    """Audit record for a quarantined landing-zone candidate."""

    site_id: str
    sector_id: str
    reason: str
    risk_score: float
    policy_epoch: int
    captured_at_s: int


@dataclass(frozen=True)
class PadConflictVerdict:
    """Safety verdict for contradictory concurrent re-measurements of one pad.

    A conflict means the reports cannot both be true about the safety posture
    of the same physical helipad (one reading clears a threshold while another
    breaches it, or obstruction status disagrees).  The pad may still be shown
    on the ranking board (``board_visible=True``) but must not be released for
    dispatch or contribute selection weights until a resolving report arrives.
    """

    site_id: str
    sector_id: str
    is_conflict: bool
    reasons: tuple[str, ...]
    conservative_wire_m: float
    conservative_dust_index: float
    risk_score: float
    latest_captured_at_s: int
    report_count: int

    @property
    def hold_reason(self) -> str:
        return "conflicting_remeasurements" + (":" + "+".join(self.reasons) if self.reasons else "")


@dataclass(frozen=True)
class GatedSiteRecord:
    """Candidate landing zone after rotor hazard attenuation and quarantine evaluation."""

    canonical_key: str
    site_id: str
    sector_id: str
    captured_at_s: int
    standardized: tuple[float, float, float, float]
    downdraft_confidence: float
    label_suitability: float
    base_weight: float
    attenuation_factor: float
    gated_weight: float
    risk_score: float
    quarantined: bool
    active_mask: int
    hold_reason: str
    policy_epoch: int


@dataclass(frozen=True)
class HazardGateBatchReport:
    """Aggregated gating output for a landing-zone batch."""

    policy_epoch: int
    gated_records: tuple[GatedSiteRecord, ...]
    holds: tuple[HazardHoldRecord, ...]
    attenuated_count: int
    quarantined_count: int
    stale_rejected_count: int

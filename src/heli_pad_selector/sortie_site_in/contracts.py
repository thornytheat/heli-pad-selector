"""Data contracts for emergency rescue landing-zone telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "slope_deg",
    "density_alt_ft",
    "crosswind_kt",
    "approach_clearance_m",
)

SENTINEL_SITE_PREFIXES: tuple[str, ...] = ("PAD_", "SENTINEL_", "MASKED_")


class SiteIngestionError(ValueError):
    """Raised when sortie telemetry ingestion inputs fail schema validation."""


@dataclass(frozen=True)
class LandingZoneTelemetry:
    """Raw candidate landing-zone observation from aerial or ground recon."""

    site_id: str
    sector_id: str
    captured_at_s: int
    slope_deg: float
    density_alt_ft: float
    crosswind_kt: float
    approach_clearance_m: float
    wire_proximity_m: float = 200.0
    dust_index: float = 0.2
    label_suitability: float = 0.5
    sample_weight: float = 1.0
    obstructed: bool = False
    is_padding: bool = False
    policy_epoch: int = 1

    def feature_vector(self) -> tuple[float, float, float, float]:
        """Return the four numeric terrain and wind features in canonical order."""
        return (
            float(self.slope_deg),
            float(self.density_alt_ft),
            float(self.crosswind_kt),
            float(self.approach_clearance_m),
        )

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_epoch: int = 1) -> "LandingZoneTelemetry":
        """Parse a telemetry dictionary with strict field conversion."""
        try:
            return cls(
                site_id=str(raw["site_id"]),
                sector_id=str(raw["sector_id"]),
                captured_at_s=int(raw["captured_at_s"]),
                slope_deg=float(raw["slope_deg"]),
                density_alt_ft=float(raw["density_alt_ft"]),
                crosswind_kt=float(raw["crosswind_kt"]),
                approach_clearance_m=float(raw["approach_clearance_m"]),
                wire_proximity_m=float(raw.get("wire_proximity_m", 200.0)),
                dust_index=float(raw.get("dust_index", 0.2)),
                label_suitability=float(raw.get("label_suitability", 0.5)),
                sample_weight=float(raw.get("sample_weight", 1.0)),
                obstructed=bool(raw.get("obstructed", False)),
                is_padding=bool(raw.get("is_padding", False)),
                policy_epoch=int(raw.get("policy_epoch", default_epoch)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SiteIngestionError(f"Malformed telemetry record: {exc}") from exc


@dataclass(frozen=True)
class SortieWindowSpec:
    """Causal dispatch cutoff and sector scope for a rescue sortie wave."""

    sortie_id: str
    cutoff_ts_s: int
    min_ts_s: int = 0
    policy_epoch: int = 1
    allowed_sectors: tuple[str, ...] = ()

    def validate(self) -> None:
        """Ensure causal window boundaries and policy epoch are valid."""
        if not self.sortie_id.strip():
            raise SiteIngestionError("sortie_id must be non-empty")
        if self.cutoff_ts_s < self.min_ts_s:
            raise SiteIngestionError("cutoff_ts_s cannot precede min_ts_s")
        if self.policy_epoch < 1:
            raise SiteIngestionError("policy_epoch must be >= 1")


@dataclass(frozen=True)
class SanitizedSiteRecord:
    """Normalized, canonically keyed landing-zone record ready for feature scaling."""

    canonical_key: str
    site_id: str
    sector_id: str
    captured_at_s: int
    features: tuple[float, float, float, float]
    wire_proximity_m: float
    dust_index: float
    label_suitability: float
    effective_weight: float
    active_mask: int
    mask_reason: str
    policy_epoch: int
    record_digest: str


@dataclass(frozen=True)
class SanitizedSiteSlice:
    """Deterministic telemetry slice emitted by sortie ingestion."""

    sortie_id: str
    cutoff_ts_s: int
    policy_epoch: int
    records: tuple[SanitizedSiteRecord, ...]
    active_count: int
    masked_count: int
    causal_rejected_count: int
    invalid_rejected_count: int
    sector_counts: dict[str, int] = field(default_factory=dict)
    slice_digest: str = ""

    def active_records(self) -> tuple[SanitizedSiteRecord, ...]:
        """Return only unmasked active landing-zone records."""
        return tuple(rec for rec in self.records if rec.active_mask == 1)

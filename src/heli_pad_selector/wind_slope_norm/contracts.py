"""Contracts for shifted centered moments and downdraft-safe confidence scaling."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_COUNT: int = 4
QUANT_SCALE: int = 1_000_000


@dataclass(frozen=True)
class NormalizationConfig:
    """Numerical safety boundaries for landing-zone feature standardization."""

    variance_floor: float = 1e-6
    z_clip_bound: float = 12.0
    downdraft_temperature: float = 1.0

    def validate(self) -> None:
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        if self.z_clip_bound <= 0.0:
            raise ValueError("z_clip_bound must be positive")
        if self.downdraft_temperature <= 0.0:
            raise ValueError("downdraft_temperature must be positive")


@dataclass(frozen=True)
class MomentDimensionState:
    """Exact re-anchored integer moments for a single feature axis."""

    weight_q: int
    anchor_q: int
    sum_shifted_q: int
    sum_sq_shifted_q: int

    @classmethod
    def empty(cls) -> "MomentDimensionState":
        return cls(weight_q=0, anchor_q=0, sum_shifted_q=0, sum_sq_shifted_q=0)

    def is_empty(self) -> bool:
        return self.weight_q <= 0


@dataclass(frozen=True)
class SectorMomentState:
    """Associative and commutative four-axis moment summary for active zones."""

    active_count: int
    total_weight_q: int
    dims: tuple[MomentDimensionState, MomentDimensionState, MomentDimensionState, MomentDimensionState]
    means: tuple[float, float, float, float]
    stds: tuple[float, float, float, float]
    safe_scales: tuple[float, float, float, float]
    collapsed_dims: tuple[str, ...]
    is_empty: bool


@dataclass(frozen=True)
class NormalizedSiteFeatures:
    """Standardized terrain/wind features coupled with downdraft confidence weight."""

    canonical_key: str
    site_id: str
    sector_id: str
    captured_at_s: int
    standardized: tuple[float, float, float, float]
    z_norm: float
    downdraft_confidence: float
    wire_proximity_m: float
    dust_index: float
    label_suitability: float
    effective_weight: float
    active_mask: int
    mask_reason: str
    policy_epoch: int

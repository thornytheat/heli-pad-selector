"""Data contracts for integer micro-unit sector folding and exact site retraction."""

from __future__ import annotations

from dataclasses import dataclass, field

MICRO_SCALE: int = 1_000_000_000


class SectorFoldError(ValueError):
    """Raised when sector shard folding encounters epoch mismatch or invalid state."""


@dataclass(frozen=True)
class SiteRankingEntry:
    """Deterministic ranked landing-zone output entry."""

    canonical_key: str
    site_id: str
    sector_id: str
    score_micro: int
    score: float
    weight_micro: int
    risk_score: float
    policy_epoch: int
    # Clearance posture: "released" pads drive the fold/weights; "conflict_hold"
    # pads are shown on the board but are not cleared for dispatch; "quarantined"
    # pads are isolated hazards retained only in the alarm ledger/board audit view.
    status: str = "released"
    hold_reason: str = ""

    @property
    def released(self) -> bool:
        """Whether the pad is cleared for selection and contributes weights."""
        return self.status == "released"


@dataclass(frozen=True)
class SectorAccumulatorState:
    """Exact commutative integer accumulator across search-and-rescue sectors."""

    policy_epoch: int
    active_count: int
    total_weight_micro: int
    weighted_score_sum_micro: int
    weighted_feature_sums_micro: tuple[int, int, int, int]
    site_scores_micro: dict[str, int] = field(default_factory=dict)
    site_weights_micro: dict[str, int] = field(default_factory=dict)
    site_feature_contribs_micro: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    site_meta: dict[str, tuple[str, str, float]] = field(default_factory=dict)
    sector_weight_micro: dict[str, int] = field(default_factory=dict)
    retracted_keys: tuple[str, ...] = ()
    state_digest: str = ""

    def weighted_mean_score(self) -> float:
        """Return exact weighted average ranking score across active landing zones."""
        if self.total_weight_micro <= 0:
            return 0.0
        return self.weighted_score_sum_micro / self.total_weight_micro

    def weighted_feature_means(self) -> tuple[float, float, float, float]:
        """Return exact weighted mean standardized feature vector across active sites."""
        if self.total_weight_micro <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        denom = float(self.total_weight_micro)
        return tuple(val / denom for val in self.weighted_feature_sums_micro)  # type: ignore[return-value]

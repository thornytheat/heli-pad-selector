"""Contracts for batch-invariance parity, fault replay, and linear memory probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParityScenarioOutcome:
    """Deterministic numerical outputs captured for one partitioning or ordering scenario."""

    scenario_name: str
    ranking_site_ids: tuple[str, ...]
    state_digest: str
    grad_w_micro: tuple[int, int, int, int]
    grad_b_micro: int
    updated_weights: tuple[float, float, float, float]
    updated_bias: float
    active_count: int


@dataclass(frozen=True)
class ParityVerificationReport:
    """Cross-scenario parity report covering single, micro, full, shuffled, shard, and padded modes."""

    passed: bool
    max_weight_diff: float
    max_bias_diff: float
    max_grad_micro_diff: int
    baseline_digest: str
    baseline_ranking: tuple[str, ...]
    scenarios: tuple[ParityScenarioOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "max_weight_diff": self.max_weight_diff,
            "max_bias_diff": self.max_bias_diff,
            "max_grad_micro_diff": self.max_grad_micro_diff,
            "baseline_digest": self.baseline_digest,
            "baseline_ranking": list(self.baseline_ranking),
            "scenarios": [
                {
                    "scenario_name": sc.scenario_name,
                    "active_count": sc.active_count,
                    "state_digest": sc.state_digest,
                    "grad_w_micro": list(sc.grad_w_micro),
                    "grad_b_micro": sc.grad_b_micro,
                    "ranking_site_ids": list(sc.ranking_site_ids),
                }
                for sc in self.scenarios
            ],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification report for late-site retraction and post-rollback cross-module isolation."""

    stale_gate_blocked: bool
    stale_fold_blocked: bool
    stale_grad_blocked: bool
    retraction_exact_match: bool
    rollback_epoch_bumped: bool
    all_passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryBaselineReport:
    """Tracemalloc peak-allocation scaling report validating linear O(N) memory footprint."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    growth_ratio: float
    linear_bound_ok: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_kb": round(self.small_peak_kb, 3),
            "large_peak_kb": round(self.large_peak_kb, 3),
            "growth_ratio": round(self.growth_ratio, 4),
            "linear_bound_ok": self.linear_bound_ok,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }

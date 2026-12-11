"""Contracts for micro-batch landing-zone ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_INITIAL_WEIGHTS: tuple[float, float, float, float] = (-0.45, -0.25, -0.40, 0.55)


class GradientFenceError(RuntimeError):
    """Raised when a stale gradient accumulator tries to update a newer model or epoch."""


@dataclass(frozen=True)
class GradScheduleConfig:
    """Hyperparameters for sortie-wave decay schedule and L2 gradient norm clipping."""

    base_lr: float = 0.08
    decay_rate: float = 0.15
    min_lr: float = 0.005
    max_grad_norm: float = 1.5
    l2_reg: float = 0.01

    def validate(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr <= 0.0 or self.min_lr > self.base_lr:
            raise ValueError("Invalid learning-rate bounds")
        if self.decay_rate < 0.0:
            raise ValueError("decay_rate must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.l2_reg < 0.0:
            raise ValueError("l2_reg must be non-negative")


@dataclass(frozen=True)
class RankingModelSnapshot:
    """Immutable landing-zone ranking parameters pinned to version and safety epoch."""

    version_id: int
    policy_epoch: int
    wave_index: int
    weights: tuple[float, float, float, float]
    bias: float

    @classmethod
    def initial(cls, policy_epoch: int = 1) -> "RankingModelSnapshot":
        return cls(
            version_id=1,
            policy_epoch=policy_epoch,
            wave_index=0,
            weights=DEFAULT_INITIAL_WEIGHTS,
            bias=0.15,
        )


@dataclass(frozen=True)
class MicroGradAccumulator:
    """Exact 1e9 integer micro-unit gradient accumulator fenced by version and epoch."""

    base_version_id: int
    policy_epoch: int
    active_count: int
    weight_sum_micro: int
    grad_w_micro: tuple[int, int, int, int]
    grad_b_micro: int
    loss_sum_micro: int
    accumulated_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class GradientStepResult:
    """Audit output of applying an accumulated micro-batch gradient wave."""

    new_snapshot: RankingModelSnapshot
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    mean_loss: float
    applied_count: int
    grad_w_micro: tuple[int, int, int, int]
    grad_b_micro: int

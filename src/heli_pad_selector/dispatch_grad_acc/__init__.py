"""Public facade for micro-batch site-ranking gradient accumulation and clipping."""

from heli_pad_selector.dispatch_grad_acc.contracts import (
    DEFAULT_INITIAL_WEIGHTS,
    GradientFenceError,
    GradientStepResult,
    GradScheduleConfig,
    MicroGradAccumulator,
    RankingModelSnapshot,
)
from heli_pad_selector.dispatch_grad_acc.service import DispatchGradientAccumulator

__all__ = [
    "DEFAULT_INITIAL_WEIGHTS",
    "DispatchGradientAccumulator",
    "GradScheduleConfig",
    "GradientFenceError",
    "GradientStepResult",
    "MicroGradAccumulator",
    "RankingModelSnapshot",
]

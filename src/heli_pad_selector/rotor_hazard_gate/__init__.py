"""Public facade for rotor wire-strike, brownout attenuation, and quarantine gating."""

from heli_pad_selector.rotor_hazard_gate.contracts import (
    GatedSiteRecord,
    HazardGateBatchReport,
    HazardGatePolicy,
    HazardHoldRecord,
    PadConflictVerdict,
    StalePolicyEpochError,
)
from heli_pad_selector.rotor_hazard_gate.service import RotorHazardGate

__all__ = [
    "GatedSiteRecord",
    "HazardGateBatchReport",
    "HazardGatePolicy",
    "HazardHoldRecord",
    "PadConflictVerdict",
    "RotorHazardGate",
    "StalePolicyEpochError",
]

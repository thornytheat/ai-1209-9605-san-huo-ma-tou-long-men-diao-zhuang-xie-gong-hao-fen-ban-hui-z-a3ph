from __future__ import annotations

from dataclasses import dataclass

GATE_PASS = "PASS"
GATE_DAMPED = "DAMPED"
GATE_QUARANTINED = "QUARANTINED"


@dataclass(frozen=True)
class CraneShardVerdict:
    """Gate inspection outcome for a single gantry crane shard within a shift."""

    crane_id: str
    status: str
    damping_scale: float
    active_cycles: int
    overload_cycles: int
    wind_halt_cycles: int
    max_ton_observed: float
    max_wind_observed: float
    zscore_deviation: float
    reason: str


@dataclass(frozen=True)
class BerthGateDecision:
    """Shift-level gating verdict enforcing version fence and shard damping."""

    shift_id: str
    rule_version: int
    tariff_hash: str
    overall_status: str
    crane_verdicts: tuple[CraneShardVerdict, ...]
    crane_scale_items: tuple[tuple[str, float], ...]
    approved_for_commit: bool
    rollback_recommended: bool
    summary_reason: str

    def scale_map(self) -> dict[str, float]:
        return dict(self.crane_scale_items)

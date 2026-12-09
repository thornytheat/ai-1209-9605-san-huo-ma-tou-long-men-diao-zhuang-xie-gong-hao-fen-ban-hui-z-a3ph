from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedCycleFeature:
    """Calibrated feature vector for a single crane cycle with strict zero-masking."""

    record_id: str
    shift_id: str
    shift_seq: int
    crane_id: str
    cycle_seq: int
    rule_version: int
    tariff_hash: str
    is_active: bool
    mask_reason: str
    effective_weight: float
    ton_norm: float
    lift_norm: float
    travel_norm: float
    net_energy_kwh: float
    raw_tons: float
    raw_energy_kwh: float
    wind_mps: float

    def canonical_key(self) -> tuple[int, str, str, int, str]:
        return (self.shift_seq, self.shift_id, self.crane_id, self.cycle_seq, self.record_id)


@dataclass(frozen=True)
class BucketScaleStats:
    """Shift or micro-batch dispersion summary excluding all masked and idle slots."""

    active_count: int
    masked_count: int
    mean_tons: float
    std_tons: float
    mean_energy_per_ton: float
    variance_guarded: bool
    empty_bucket: bool
    rule_version: int


@dataclass(frozen=True)
class ZeroedBatchFrame:
    """Normalized cycle frame paired with guarded bucket statistics."""

    features: tuple[NormalizedCycleFeature, ...]
    bucket_stats: BucketScaleStats
    rule_version: int
    tariff_hash: str

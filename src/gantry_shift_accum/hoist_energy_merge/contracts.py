from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShardAccumulator:
    """Order-invariant, high-precision sufficient statistics for a crane or micro-batch shard."""

    shard_id: str
    rule_version: int
    tariff_hash: str
    active_count: int
    masked_count: int
    sum_weight: str
    sum_weighted_ton_norm: str
    sum_weighted_lift_norm: str
    sum_weighted_travel_norm: str
    sum_weighted_energy: str
    ton_anchor: str
    sum_ton_delta: str
    sum_ton_delta_sq: str
    max_scaled_energy: float
    sum_exp_scaled_energy: float
    crane_ids: tuple[str, ...]
    canonical_digest: str


@dataclass(frozen=True)
class MergedEnergyStats:
    """Finalized cross-crane energy and tonnage reduction summary."""

    rule_version: int
    tariff_hash: str
    active_count: int
    masked_count: int
    total_tonnage: float
    mean_ton_norm: float
    mean_lift_norm: float
    mean_travel_norm: float
    mean_kwh_per_ton: float
    ton_variance: float
    ton_std: float
    energy_concentration_log: float
    crane_ids: tuple[str, ...]
    empty_reduction: bool

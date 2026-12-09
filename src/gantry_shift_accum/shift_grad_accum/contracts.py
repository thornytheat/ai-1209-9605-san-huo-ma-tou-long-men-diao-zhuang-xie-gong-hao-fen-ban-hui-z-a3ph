from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShiftGradBuffer:
    """Version-bound shift gradient accumulator across micro-batches or crane shards."""

    shift_id: str
    rule_version: int
    tariff_hash: str
    base_weights: tuple[float, float, float]
    active_count: int
    masked_count: int
    sum_weight: str
    sum_grad_ton: str
    sum_grad_lift: str
    sum_grad_travel: str
    sum_weighted_loss: str
    crane_ids: tuple[str, ...]


@dataclass(frozen=True)
class StepUpdateResult:
    """Finalized clipped parameter update for a single shift."""

    shift_id: str
    rule_version: int
    tariff_hash: str
    prev_weights: tuple[float, float, float]
    raw_gradient: tuple[float, float, float]
    clipped_gradient: tuple[float, float, float]
    updated_weights: tuple[float, float, float]
    mean_loss: float
    was_clipped: bool
    empty_step: bool

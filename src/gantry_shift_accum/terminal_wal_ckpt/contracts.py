from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


class WalStorageError(Exception):
    """Base exception for terminal WAL ledger operations."""


class OptimisticLockConflictError(WalStorageError):
    """Raised when expected_lock_rev does not match current WAL lock_rev."""


class IdempotencyConflictError(WalStorageError):
    """Raised when an idempotency key is reused with a different payload digest."""


class VersionNotFoundError(WalStorageError):
    """Raised when a requested tariff calibration rule version does not exist."""


class VersionMismatchError(WalStorageError):
    """Raised when staged artifacts do not match the active tariff rule version."""


@dataclass(frozen=True)
class TariffRuleVersion:
    """Versioned calibration and optimization rule for bulk crane shifts."""

    rule_version: int
    tariff_scale: float
    hoist_efficiency_factor: float
    baseline_kwh_offset: float
    overload_ton_limit: float
    wind_halt_mps: float
    learning_rate: float
    grad_clip_norm: float
    coeff_decay: float
    is_active: bool = True
    created_at_ms: int = 0
    notes: str = ""
    base_weights: tuple[float, float, float] | None = None

    def tariff_hash(self) -> str:
        """Compute deterministic digest binding downstream modules to rule parameters."""
        payload = {
            "rule_version": self.rule_version,
            "tariff_scale": round(float(self.tariff_scale), 12),
            "hoist_efficiency_factor": round(float(self.hoist_efficiency_factor), 12),
            "baseline_kwh_offset": round(float(self.baseline_kwh_offset), 12),
            "overload_ton_limit": round(float(self.overload_ton_limit), 12),
            "wind_halt_mps": round(float(self.wind_halt_mps), 12),
            "learning_rate": round(float(self.learning_rate), 12),
            "grad_clip_norm": round(float(self.grad_clip_norm), 12),
            "coeff_decay": round(float(self.coeff_decay), 12),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]


@dataclass(frozen=True)
class ShiftCheckpoint:
    """Committed shift energy checkpoint bound to a specific rule version."""

    shift_id: str
    shift_seq: int
    rule_version: int
    tariff_hash: str
    active_cycles: int
    total_tonnage: float
    mean_kwh_per_ton: float
    weights: tuple[float, float, float]
    status: str
    lock_rev: int
    updated_at_ms: int
    base_weights: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class LedgerReceipt:
    """Result of an idempotent shift commit transaction."""

    idempotency_key: str
    payload_hash: str
    shift_id: str
    rule_version: int
    lock_rev: int
    weights: tuple[float, float, float]
    deduplicated: bool
    status: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Summary of rule version rollback and downstream isolation."""

    target_version: int
    previous_version: int
    isolated_checkpoints: int
    isolated_shards: int
    restored_weights: tuple[float, float, float]
    lock_rev: int
    reactivated_checkpoints: int = 0
    reactivated_shards: int = 0


@dataclass(frozen=True)
class TerminalLedgerState:
    """Snapshot of the active ledger metadata, weights, and committed checkpoints."""

    active_rule: TariffRuleVersion
    lock_rev: int
    weights: tuple[float, float, float]
    committed_shifts: tuple[ShiftCheckpoint, ...]
    isolated_shifts: tuple[ShiftCheckpoint, ...]
    retracted_shards: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class ShiftCorrectionEntry:
    """One recomputed shift checkpoint inside an atomic correction transaction.

    `shard_payloads` of None keeps the stored shard rows untouched; a provided
    mapping replaces the shift's ACTIVE shard payloads (retracted crane rows are
    still tombstoned by the retraction step of the same transaction).
    """

    shift_id: str
    shift_seq: int
    tariff_hash: str
    active_cycles: int
    total_tonnage: float
    mean_kwh_per_ton: float
    weights: tuple[float, float, float]
    base_weights: tuple[float, float, float]
    shard_payloads: dict[str, list[dict[str, Any]]] | None

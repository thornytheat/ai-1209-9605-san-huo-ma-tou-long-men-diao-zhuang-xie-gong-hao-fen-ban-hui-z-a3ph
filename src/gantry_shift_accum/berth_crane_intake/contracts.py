from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SLOT_ACTIVE = "ACTIVE"
SLOT_IDLE_BERTH = "IDLE_BERTH"
SLOT_EMPTY_RETURN = "EMPTY_RETURN"
SLOT_PADDING = "PADDING"
VALID_SLOT_KINDS = frozenset({SLOT_ACTIVE, SLOT_IDLE_BERTH, SLOT_EMPTY_RETURN, SLOT_PADDING})
MISSING_SENTINELS = frozenset({-9999.0, -999.0, -1.0})


@dataclass(frozen=True)
class ShiftHorizon:
    """Evaluation horizon cutoff preventing future-shift data from entering current batches."""

    cutoff_shift_seq: int
    cutoff_epoch_ms: int


@dataclass(frozen=True)
class CraneCycleRecord:
    """Single dry-bulk gantry crane grab-and-hoist telemetry cycle."""

    record_id: str
    shift_id: str
    shift_seq: int
    crane_id: str
    cycle_seq: int
    cycle_ts_ms: int
    grab_tons: float
    hoist_height_m: float
    trolley_span_m: float
    energy_kwh: float
    wind_mps: float = 4.0
    slot_kind: str = SLOT_ACTIVE
    is_valid: bool = True

    def canonical_key(self) -> tuple[int, str, str, int, str]:
        """Deterministic sort key independent of network arrival order."""
        return (self.shift_seq, self.shift_id, self.crane_id, self.cycle_seq, self.record_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "shift_id": self.shift_id,
            "shift_seq": self.shift_seq,
            "crane_id": self.crane_id,
            "cycle_seq": self.cycle_seq,
            "cycle_ts_ms": self.cycle_ts_ms,
            "grab_tons": self.grab_tons,
            "hoist_height_m": self.hoist_height_m,
            "trolley_span_m": self.trolley_span_m,
            "energy_kwh": self.energy_kwh,
            "wind_mps": self.wind_mps,
            "slot_kind": self.slot_kind,
            "is_valid": self.is_valid,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CraneCycleRecord:
        return cls(
            record_id=str(raw["record_id"]),
            shift_id=str(raw["shift_id"]),
            shift_seq=int(raw["shift_seq"]),
            crane_id=str(raw["crane_id"]),
            cycle_seq=int(raw["cycle_seq"]),
            cycle_ts_ms=int(raw["cycle_ts_ms"]),
            grab_tons=float(raw["grab_tons"]),
            hoist_height_m=float(raw["hoist_height_m"]),
            trolley_span_m=float(raw["trolley_span_m"]),
            energy_kwh=float(raw["energy_kwh"]),
            wind_mps=float(raw.get("wind_mps", 4.0)),
            slot_kind=str(raw.get("slot_kind", SLOT_ACTIVE)),
            is_valid=bool(raw.get("is_valid", True)),
        )


@dataclass(frozen=True)
class IntakeClassification:
    """Partitioned intake output after horizon fencing and deduplication."""

    accepted: tuple[CraneCycleRecord, ...]
    masked_slots: tuple[CraneCycleRecord, ...]
    future_blocked: tuple[CraneCycleRecord, ...]
    retracted_blocked: tuple[CraneCycleRecord, ...]
    duplicate_dropped: int


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed-width slice of crane cycle records for micro-batch execution."""

    slice_index: int
    shift_id: str
    records: tuple[CraneCycleRecord, ...]

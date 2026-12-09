from __future__ import annotations

import math
from typing import Iterable

from .contracts import (
    MISSING_SENTINELS,
    SLOT_ACTIVE,
    VALID_SLOT_KINDS,
    CraneCycleRecord,
    IntakeClassification,
    MicroBatchSlice,
    ShiftHorizon,
)


class BerthCycleIngestor:
    """Ingests berth gantry crane telemetry, blocks future-shift leakage, and slices micro-batches."""

    @staticmethod
    def _is_masked_slot(rec: CraneCycleRecord) -> bool:
        if not rec.is_valid:
            return True
        if rec.slot_kind not in VALID_SLOT_KINDS or rec.slot_kind != SLOT_ACTIVE:
            return True
        vals = (rec.grab_tons, rec.hoist_height_m, rec.trolley_span_m, rec.energy_kwh, rec.wind_mps)
        if any(not math.isfinite(v) for v in vals):
            return True
        if any(v in MISSING_SENTINELS for v in (rec.grab_tons, rec.hoist_height_m, rec.trolley_span_m, rec.energy_kwh)):
            return True
        if rec.grab_tons <= 0.0 or rec.hoist_height_m < 0.0 or rec.trolley_span_m < 0.0 or rec.energy_kwh < 0.0:
            return True
        return False

    def classify_and_fence(
        self,
        records: Iterable[CraneCycleRecord],
        horizon: ShiftHorizon,
        retracted_shards: set[tuple[str, str]] | None = None,
    ) -> IntakeClassification:
        """Deduplicate, quarantine future-shift records, and separate masked berth slots."""
        retracted = retracted_shards or set()
        seen_keys: set[tuple[int, str, str, int, str]] = set()
        accepted: list[CraneCycleRecord] = []
        masked_slots: list[CraneCycleRecord] = []
        future_blocked: list[CraneCycleRecord] = []
        retracted_blocked: list[CraneCycleRecord] = []
        duplicate_dropped = 0

        for rec in records:
            key = rec.canonical_key()
            if key in seen_keys:
                duplicate_dropped += 1
                continue
            seen_keys.add(key)

            if rec.shift_seq > horizon.cutoff_shift_seq or rec.cycle_ts_ms > horizon.cutoff_epoch_ms:
                future_blocked.append(rec)
                continue

            if (rec.shift_id, rec.crane_id) in retracted:
                retracted_blocked.append(rec)
                continue

            if self._is_masked_slot(rec):
                masked_slots.append(rec)
            else:
                accepted.append(rec)

        accepted.sort(key=lambda r: r.canonical_key())
        masked_slots.sort(key=lambda r: r.canonical_key())
        future_blocked.sort(key=lambda r: r.canonical_key())
        retracted_blocked.sort(key=lambda r: r.canonical_key())

        return IntakeClassification(
            accepted=tuple(accepted),
            masked_slots=tuple(masked_slots),
            future_blocked=tuple(future_blocked),
            retracted_blocked=tuple(retracted_blocked),
            duplicate_dropped=duplicate_dropped,
        )

    @staticmethod
    def build_padded_slot(
        shift_id: str,
        shift_seq: int,
        crane_id: str,
        pad_index: int,
        cycle_ts_ms: int,
    ) -> CraneCycleRecord:
        """Construct an explicit PADDING slot for fixed-width batch framing tests."""
        return CraneCycleRecord(
            record_id=f"PAD-{shift_id}-{crane_id}-{pad_index}",
            shift_id=shift_id,
            shift_seq=shift_seq,
            crane_id=crane_id,
            cycle_seq=900000 + pad_index,
            cycle_ts_ms=cycle_ts_ms,
            grab_tons=0.0,
            hoist_height_m=0.0,
            trolley_span_m=0.0,
            energy_kwh=0.0,
            wind_mps=0.0,
            slot_kind="PADDING",
            is_valid=True,
        )

    def slice_micro_batches(
        self,
        records: Iterable[CraneCycleRecord],
        micro_batch_size: int,
        sort_canonically: bool = True,
    ) -> list[MicroBatchSlice]:
        """Partition records into shift-grouped micro-batches of bounded width."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        by_shift: dict[str, list[CraneCycleRecord]] = {}
        for rec in records:
            by_shift.setdefault(rec.shift_id, []).append(rec)

        slices: list[MicroBatchSlice] = []
        slice_idx = 0
        for shift_id in sorted(by_shift.keys()):
            shift_recs = by_shift[shift_id]
            if sort_canonically:
                shift_recs.sort(key=lambda r: r.canonical_key())
            for offset in range(0, len(shift_recs), micro_batch_size):
                chunk = tuple(shift_recs[offset : offset + micro_batch_size])
                slices.append(
                    MicroBatchSlice(
                        slice_index=slice_idx,
                        shift_id=shift_id,
                        records=chunk,
                    )
                )
                slice_idx += 1
        return slices

    @staticmethod
    def partition_by_crane_shard(
        records: Iterable[CraneCycleRecord],
    ) -> dict[str, tuple[CraneCycleRecord, ...]]:
        """Group cycle records by crane_id in canonical order."""
        shards: dict[str, list[CraneCycleRecord]] = {}
        for rec in records:
            shards.setdefault(rec.crane_id, []).append(rec)
        return {
            crane_id: tuple(sorted(recs, key=lambda r: r.canonical_key()))
            for crane_id, recs in sorted(shards.items())
        }

    @staticmethod
    def group_by_shift(
        records: Iterable[CraneCycleRecord],
    ) -> dict[str, tuple[CraneCycleRecord, ...]]:
        """Group cycle records by (shift_seq, shift_id) order."""
        grouped: dict[tuple[int, str], list[CraneCycleRecord]] = {}
        for rec in records:
            grouped.setdefault((rec.shift_seq, rec.shift_id), []).append(rec)
        result: dict[str, tuple[CraneCycleRecord, ...]] = {}
        for seq, shift_id in sorted(grouped.keys()):
            recs = sorted(grouped[(seq, shift_id)], key=lambda r: r.canonical_key())
            result[shift_id] = tuple(recs)
        return result

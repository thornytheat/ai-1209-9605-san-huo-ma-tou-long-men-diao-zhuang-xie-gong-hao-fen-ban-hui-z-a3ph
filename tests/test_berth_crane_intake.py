from __future__ import annotations

import math
import unittest

from gantry_shift_accum.berth_crane_intake.contracts import (
    SLOT_ACTIVE,
    SLOT_EMPTY_RETURN,
    SLOT_IDLE_BERTH,
    SLOT_PADDING,
    CraneCycleRecord,
    ShiftHorizon,
)
from gantry_shift_accum.berth_crane_intake.service import BerthCycleIngestor


def _rec(
    record_id: str,
    shift_seq: int = 1,
    crane_id: str = "GC-01",
    cycle_seq: int = 1,
    cycle_ts_ms: int = 1000,
    grab_tons: float = 25.0,
    slot_kind: str = SLOT_ACTIVE,
    is_valid: bool = True,
) -> CraneCycleRecord:
    return CraneCycleRecord(
        record_id=record_id,
        shift_id=f"SHIFT-{shift_seq}",
        shift_seq=shift_seq,
        crane_id=crane_id,
        cycle_seq=cycle_seq,
        cycle_ts_ms=cycle_ts_ms,
        grab_tons=grab_tons,
        hoist_height_m=15.0,
        trolley_span_m=24.0,
        energy_kwh=40.0,
        wind_mps=5.0,
        slot_kind=slot_kind,
        is_valid=is_valid,
    )


class TestBerthCraneIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = BerthCycleIngestor()
        self.horizon = ShiftHorizon(cutoff_shift_seq=2, cutoff_epoch_ms=5000)

    def test_future_shift_sequence_and_timestamp_are_blocked(self) -> None:
        records = [
            _rec("r1", shift_seq=2, cycle_ts_ms=4000),
            _rec("r2", shift_seq=3, cycle_ts_ms=4500),
            _rec("r3", shift_seq=2, cycle_ts_ms=5001),
        ]
        out = self.ingestor.classify_and_fence(records, self.horizon)
        self.assertEqual([r.record_id for r in out.accepted], ["r1"])
        self.assertEqual([r.record_id for r in out.future_blocked], ["r3", "r2"])

    def test_idle_padding_and_sentinel_slots_classified_masked(self) -> None:
        records = [
            _rec("r-ok", grab_tons=22.0),
            _rec("r-pad", grab_tons=0.0, slot_kind=SLOT_PADDING),
            _rec("r-idle", grab_tons=0.0, slot_kind=SLOT_IDLE_BERTH),
            _rec("r-empty", grab_tons=0.0, slot_kind=SLOT_EMPTY_RETURN),
            _rec("r-sent", grab_tons=-9999.0),
            _rec("r-nan", grab_tons=math.nan),
        ]
        out = self.ingestor.classify_and_fence(records, self.horizon)
        self.assertEqual([r.record_id for r in out.accepted], ["r-ok"])
        self.assertEqual(len(out.masked_slots), 5)

    def test_duplicate_canonical_keys_are_dropped(self) -> None:
        r1 = _rec("r1", shift_seq=1, crane_id="GC-01", cycle_seq=7)
        r1_dup = _rec("r1", shift_seq=1, crane_id="GC-01", cycle_seq=7)
        out = self.ingestor.classify_and_fence([r1, r1_dup], self.horizon)
        self.assertEqual(len(out.accepted), 1)
        self.assertEqual(out.duplicate_dropped, 1)

    def test_retracted_crane_shard_is_excluded(self) -> None:
        records = [
            _rec("r1", shift_seq=1, crane_id="GC-01", cycle_seq=1),
            _rec("r2", shift_seq=1, crane_id="GC-02", cycle_seq=2),
        ]
        out = self.ingestor.classify_and_fence(
            records, self.horizon, retracted_shards={("SHIFT-1", "GC-02")}
        )
        self.assertEqual([r.record_id for r in out.accepted], ["r1"])
        self.assertEqual([r.record_id for r in out.retracted_blocked], ["r2"])

    def test_micro_batch_slicing_preserves_canonical_order(self) -> None:
        records = [
            _rec("r3", shift_seq=1, crane_id="GC-02", cycle_seq=3),
            _rec("r1", shift_seq=1, crane_id="GC-01", cycle_seq=1),
            _rec("r2", shift_seq=1, crane_id="GC-01", cycle_seq=2),
        ]
        slices = self.ingestor.slice_micro_batches(records, micro_batch_size=2)
        self.assertEqual(len(slices), 2)
        self.assertEqual([r.record_id for r in slices[0].records], ["r1", "r2"])
        self.assertEqual([r.record_id for r in slices[1].records], ["r3"])

    def test_partition_by_crane_shard_and_invalid_batch_width(self) -> None:
        records = [
            _rec("r2", crane_id="GC-02", cycle_seq=1),
            _rec("r1", crane_id="GC-01", cycle_seq=2),
        ]
        shards = self.ingestor.partition_by_crane_shard(records)
        self.assertEqual(list(shards.keys()), ["GC-01", "GC-02"])
        with self.assertRaises(ValueError):
            self.ingestor.slice_micro_batches(records, micro_batch_size=0)

    def test_roundtrip_serialization_preserves_fields(self) -> None:
        rec = _rec("r-ser", shift_seq=2, crane_id="GC-04", cycle_seq=9, grab_tons=31.5)
        restored = CraneCycleRecord.from_dict(rec.to_dict())
        self.assertEqual(restored, rec)


if __name__ == "__main__":
    unittest.main()

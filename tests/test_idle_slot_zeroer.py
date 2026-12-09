from __future__ import annotations

import math
import unittest

from gantry_shift_accum.berth_crane_intake.contracts import (
    SLOT_ACTIVE,
    SLOT_EMPTY_RETURN,
    SLOT_IDLE_BERTH,
    SLOT_PADDING,
    CraneCycleRecord,
)
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion


def _rule(baseline: float = 12.5, scale: float = 1.0) -> TariffRuleVersion:
    return TariffRuleVersion(
        rule_version=1,
        tariff_scale=scale,
        hoist_efficiency_factor=0.9,
        baseline_kwh_offset=baseline,
        overload_ton_limit=65.0,
        wind_halt_mps=20.0,
        learning_rate=0.04,
        grad_clip_norm=1.5,
        coeff_decay=0.005,
    )


def _cycle(
    rid: str,
    tons: float = 25.0,
    energy: float = 37.5,
    slot_kind: str = SLOT_ACTIVE,
    is_valid: bool = True,
) -> CraneCycleRecord:
    return CraneCycleRecord(
        record_id=rid,
        shift_id="S1",
        shift_seq=1,
        crane_id="GC-01",
        cycle_seq=int(rid.split("-")[-1]) if "-" in rid else 1,
        cycle_ts_ms=1000,
        grab_tons=tons,
        hoist_height_m=16.0,
        trolley_span_m=20.0,
        energy_kwh=energy,
        wind_mps=4.5,
        slot_kind=slot_kind,
        is_valid=is_valid,
    )


class TestIdleSlotZeroer(unittest.TestCase):
    def setUp(self) -> None:
        self.zeroer = IdleSlotZeroer()
        self.rule = _rule()

    def test_padding_idle_and_sentinels_produce_strict_zero_features(self) -> None:
        bad_records = [
            _cycle("c-1", tons=0.0, slot_kind=SLOT_PADDING),
            _cycle("c-2", tons=0.0, slot_kind=SLOT_IDLE_BERTH),
            _cycle("c-3", tons=10.0, slot_kind=SLOT_EMPTY_RETURN),
            _cycle("c-4", tons=-9999.0, energy=40.0),
            _cycle("c-5", tons=25.0, energy=math.inf),
            _cycle("c-6", tons=25.0, is_valid=False),
        ]
        frame = self.zeroer.normalize_batch(bad_records, self.rule)
        self.assertTrue(frame.bucket_stats.empty_bucket)
        self.assertEqual(frame.bucket_stats.active_count, 0)
        self.assertEqual(frame.bucket_stats.masked_count, 6)
        for feat in frame.features:
            self.assertFalse(feat.is_active)
            self.assertEqual(feat.effective_weight, 0.0)
            self.assertEqual(feat.ton_norm, 0.0)
            self.assertEqual(feat.net_energy_kwh, 0.0)

    def test_padding_does_not_perturb_active_bucket_stats(self) -> None:
        active = [_cycle("a-1", tons=20.0, energy=32.5), _cycle("a-2", tons=30.0, energy=42.5)]
        padded = active + [
            _cycle("p-3", tons=0.0, slot_kind=SLOT_PADDING),
            _cycle("p-4", tons=0.0, slot_kind=SLOT_IDLE_BERTH),
        ]
        f1 = self.zeroer.normalize_batch(active, self.rule)
        f2 = self.zeroer.normalize_batch(padded, self.rule)
        self.assertEqual(f1.bucket_stats.mean_tons, f2.bucket_stats.mean_tons)
        self.assertEqual(f1.bucket_stats.std_tons, f2.bucket_stats.std_tons)
        self.assertEqual(f1.bucket_stats.mean_energy_per_ton, f2.bucket_stats.mean_energy_per_ton)

    def test_flat_load_and_single_cycle_guard_against_zero_division(self) -> None:
        const_batch = [_cycle("a-1", tons=28.0), _cycle("a-2", tons=28.0)]
        frame = self.zeroer.normalize_batch(const_batch, self.rule)
        self.assertTrue(frame.bucket_stats.variance_guarded)
        self.assertEqual(frame.bucket_stats.std_tons, 0.0)
        z_map = self.zeroer.standardize_active_tons(frame.features, frame.bucket_stats)
        self.assertEqual(z_map, {"a-1": 0.0, "a-2": 0.0})

    def test_single_active_record_has_guarded_zero_std(self) -> None:
        frame = self.zeroer.normalize_batch([_cycle("a-1", tons=33.0)], self.rule)
        self.assertEqual(frame.bucket_stats.active_count, 1)
        self.assertTrue(frame.bucket_stats.variance_guarded)
        self.assertEqual(frame.bucket_stats.std_tons, 0.0)

    def test_large_offset_tonnage_preserves_precision(self) -> None:
        recs = [_cycle("a-1", tons=1e12 + 1.0, energy=30.0), _cycle("a-2", tons=1e12 + 3.0, energy=30.0)]
        frame = self.zeroer.normalize_batch(recs, self.rule)
        self.assertAlmostEqual(frame.bucket_stats.std_tons, 1.0, places=9)
        z_map = self.zeroer.standardize_active_tons(frame.features, frame.bucket_stats)
        self.assertAlmostEqual(z_map["a-1"], -1.0, places=9)
        self.assertAlmostEqual(z_map["a-2"], 1.0, places=9)

    def test_negative_physical_metrics_are_masked(self) -> None:
        neg_lift = CraneCycleRecord("n1", "S1", 1, "GC-01", 1, 1000, 20.0, -2.0, 10.0, 30.0)
        feat = self.zeroer.normalize_record(neg_lift, self.rule)
        self.assertFalse(feat.is_active)
        self.assertEqual(feat.mask_reason, "negative_physical_metric")

    def test_rule_tariff_hash_propagates_to_normalized_features(self) -> None:
        rule_v2 = _rule(baseline=8.0, scale=1.15)
        feat = self.zeroer.normalize_record(_cycle("a-1", tons=25.0, energy=38.0), rule_v2)
        self.assertEqual(feat.tariff_hash, rule_v2.tariff_hash())
        self.assertAlmostEqual(feat.net_energy_kwh, (38.0 - 8.0) * 1.15, places=9)


if __name__ == "__main__":
    unittest.main()

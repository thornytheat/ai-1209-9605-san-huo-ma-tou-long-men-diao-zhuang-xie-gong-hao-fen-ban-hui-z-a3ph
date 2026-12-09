from __future__ import annotations

import math
import random
import unittest

from gantry_shift_accum.berth_crane_intake.contracts import SLOT_PADDING, CraneCycleRecord
from gantry_shift_accum.hoist_energy_merge.service import HoistEnergyReducer
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion, VersionMismatchError


def _rule(version: int = 1, baseline: float = 12.5) -> TariffRuleVersion:
    return TariffRuleVersion(
        rule_version=version,
        tariff_scale=1.0,
        hoist_efficiency_factor=0.92,
        baseline_kwh_offset=baseline,
        overload_ton_limit=65.0,
        wind_halt_mps=20.0,
        learning_rate=0.04,
        grad_clip_norm=1.5,
        coeff_decay=0.005,
    )


def _sample_records() -> list[CraneCycleRecord]:
    return [
        CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 21.5, 14.0, 18.0, 34.2, 4.0),
        CraneCycleRecord("r2", "S1", 1, "GC-02", 2, 1100, 34.8, 18.5, 25.0, 49.6, 5.5),
        CraneCycleRecord("r3", "S1", 1, "GC-03", 3, 1200, 27.3, 16.0, 21.0, 40.4, 3.8),
        CraneCycleRecord("r4", "S1", 1, "GC-01", 4, 1300, 41.2, 20.0, 28.0, 56.8, 6.2),
        CraneCycleRecord("r5", "S1", 1, "GC-02", 5, 1400, 19.7, 13.0, 16.0, 31.1, 4.1),
    ]


class TestHoistEnergyMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.zeroer = IdleSlotZeroer()
        self.reducer = HoistEnergyReducer()
        self.rule = _rule()

    def test_shuffle_and_multi_shard_merge_exact_invariance(self) -> None:
        recs = _sample_records()
        full_feats = self.zeroer.normalize_batch(recs, self.rule).features
        full_stats = self.reducer.reduce_features(full_feats, self.rule)

        shuffled = list(recs)
        random.Random(99).shuffle(shuffled)
        shuf_feats = self.zeroer.normalize_batch(shuffled, self.rule).features
        shuf_stats = self.reducer.reduce_features(shuf_feats, self.rule)
        self.assertEqual(full_stats, shuf_stats)

        shards = [
            self.reducer.accumulate_features(full_feats[:2], self.rule, "s-a"),
            self.reducer.accumulate_features(full_feats[2:4], self.rule, "s-b"),
            self.reducer.accumulate_features(full_feats[4:], self.rule, "s-c"),
        ]
        merged_rev = self.reducer.merge_accumulators(reversed(shards), self.rule)
        merged_stats = self.reducer.finalize_stats(merged_rev)
        self.assertAlmostEqual(full_stats.total_tonnage, merged_stats.total_tonnage, places=12)
        self.assertAlmostEqual(full_stats.mean_kwh_per_ton, merged_stats.mean_kwh_per_ton, places=12)
        self.assertAlmostEqual(full_stats.ton_variance, merged_stats.ton_variance, places=12)
        self.assertAlmostEqual(
            full_stats.energy_concentration_log, merged_stats.energy_concentration_log, places=12
        )

    def test_empty_and_all_masked_shards_do_not_bias_merge(self) -> None:
        recs = _sample_records()
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        pad = self.zeroer.normalize_record(
            CraneCycleRecord("pad-1", "S1", 1, "GC-04", 9, 1900, 0.0, 0.0, 0.0, 0.0, slot_kind=SLOT_PADDING),
            self.rule,
        )
        acc_main = self.reducer.accumulate_features(feats, self.rule, "main")
        acc_empty = self.reducer.accumulate_features([pad], self.rule, "empty")
        merged = self.reducer.merge_accumulators([acc_main, acc_empty], self.rule)
        st_main = self.reducer.finalize_stats(acc_main)
        st_merged = self.reducer.finalize_stats(merged)
        self.assertEqual(st_main.total_tonnage, st_merged.total_tonnage)
        self.assertEqual(st_main.ton_variance, st_merged.ton_variance)
        self.assertEqual(st_merged.masked_count, 1)

    def test_large_offset_catastrophic_cancellation_prevented(self) -> None:
        offset_recs = [
            CraneCycleRecord("o1", "S-OFF", 1, "GC-01", 1, 1000, 1e12 + 2.0, 10.0, 15.0, 1e12 + 20.0),
            CraneCycleRecord("o2", "S-OFF", 1, "GC-02", 2, 1100, 1e12 + 6.0, 10.0, 15.0, 1e12 + 24.0),
        ]
        feats = self.zeroer.normalize_batch(offset_recs, self.rule).features
        a1 = self.reducer.accumulate_features(feats[:1], self.rule, "s1")
        a2 = self.reducer.accumulate_features(feats[1:], self.rule, "s2")
        merged = self.reducer.merge_accumulators([a1, a2], self.rule)
        stats = self.reducer.finalize_stats(merged)
        self.assertAlmostEqual(stats.ton_variance, 4.0, places=9)
        self.assertAlmostEqual(stats.ton_std, 2.0, places=9)

    def test_extreme_scale_overflow_and_underflow_protection(self) -> None:
        rule_zero = _rule(baseline=0.0)
        huge_recs = [
            CraneCycleRecord("h1", "S-H", 1, "GC-01", 1, 1000, 30.0, 15.0, 20.0, 1e120),
            CraneCycleRecord("h2", "S-H", 1, "GC-02", 2, 1100, 32.0, 15.0, 20.0, 2e120),
        ]
        tiny_recs = [
            CraneCycleRecord("t1", "S-T", 1, "GC-01", 1, 1000, 30.0, 15.0, 20.0, 1e-120),
            CraneCycleRecord("t2", "S-T", 1, "GC-02", 2, 1100, 32.0, 15.0, 20.0, 2e-120),
        ]
        h_stats = self.reducer.reduce_features(self.zeroer.normalize_batch(huge_recs, rule_zero).features, rule_zero)
        t_stats = self.reducer.reduce_features(self.zeroer.normalize_batch(tiny_recs, rule_zero).features, rule_zero)
        self.assertTrue(math.isfinite(h_stats.energy_concentration_log))
        self.assertTrue(math.isfinite(t_stats.energy_concentration_log))

    def test_empty_reduction_returns_clean_zeros(self) -> None:
        empty_acc = self.reducer.empty_accumulator("empty", self.rule)
        stats = self.reducer.finalize_stats(empty_acc)
        self.assertTrue(stats.empty_reduction)
        self.assertEqual(stats.total_tonnage, 0.0)
        self.assertEqual(stats.mean_kwh_per_ton, 0.0)

    def test_mismatched_rule_version_is_rejected(self) -> None:
        r_v1 = _rule(version=1)
        r_v2 = _rule(version=2)
        feats_v1 = self.zeroer.normalize_batch(_sample_records(), r_v1).features
        with self.assertRaises(VersionMismatchError):
            self.reducer.accumulate_features(feats_v1, r_v2)

    def test_mismatched_shard_merge_is_rejected(self) -> None:
        r_v1 = _rule(version=1)
        r_v2 = _rule(version=2)
        acc1 = self.reducer.accumulate_features(self.zeroer.normalize_batch(_sample_records()[:2], r_v1).features, r_v1)
        acc2 = self.reducer.accumulate_features(self.zeroer.normalize_batch(_sample_records()[2:], r_v2).features, r_v2)
        with self.assertRaises(VersionMismatchError):
            self.reducer.merge_accumulators([acc1, acc2], r_v1)


if __name__ == "__main__":
    unittest.main()

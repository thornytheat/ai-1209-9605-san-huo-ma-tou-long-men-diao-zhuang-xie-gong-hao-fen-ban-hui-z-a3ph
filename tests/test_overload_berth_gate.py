from __future__ import annotations

import math
import unittest

from gantry_shift_accum.berth_crane_intake.contracts import CraneCycleRecord
from gantry_shift_accum.hoist_energy_merge.service import HoistEnergyReducer
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.overload_berth_gate.contracts import (
    GATE_DAMPED,
    GATE_PASS,
    GATE_QUARANTINED,
)
from gantry_shift_accum.overload_berth_gate.service import OverloadBerthGate
from gantry_shift_accum.shift_grad_accum.contracts import StepUpdateResult
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion, VersionMismatchError


def _rule(version: int = 1) -> TariffRuleVersion:
    return TariffRuleVersion(
        rule_version=version,
        tariff_scale=1.0,
        hoist_efficiency_factor=0.92,
        baseline_kwh_offset=12.5,
        overload_ton_limit=65.0,
        wind_halt_mps=20.0,
        learning_rate=0.04,
        grad_clip_norm=1.5,
        coeff_decay=0.005,
    )


class TestOverloadBerthGate(unittest.TestCase):
    def setUp(self) -> None:
        self.zeroer = IdleSlotZeroer()
        self.reducer = HoistEnergyReducer()
        self.gate = OverloadBerthGate()
        self.rule = _rule()

    def test_nominal_and_moderate_heavy_bulk_tail_retained(self) -> None:
        recs = [
            CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 6.0),
            CraneCycleRecord("r2", "S1", 1, "GC-01", 2, 1100, 30.0, 15.0, 20.0, 44.0, 6.5),
            CraneCycleRecord("r3", "S1", 1, "GC-01", 3, 1200, 68.0, 18.0, 25.0, 79.0, 7.0),
        ]
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        stats = self.reducer.reduce_features(feats, self.rule)
        decision = self.gate.evaluate_crane_shards("S1", feats, stats, self.rule)
        self.assertEqual(decision.overall_status, GATE_PASS)
        self.assertEqual(decision.scale_map()["GC-01"], 1.0)
        self.assertEqual(decision.crane_verdicts[0].reason, "nominal_heavy_bulk_retained")

    def test_severe_overload_shard_is_damped_without_halting_berth(self) -> None:
        recs = [
            CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 5.0),
            CraneCycleRecord("r2", "S1", 1, "GC-01", 2, 1100, 30.0, 15.0, 20.0, 44.0, 5.0),
            CraneCycleRecord("r3", "S1", 1, "GC-02", 1, 1200, 95.0, 20.0, 28.0, 110.0, 5.0),
        ]
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        stats = self.reducer.reduce_features(feats, self.rule)
        decision = self.gate.evaluate_crane_shards("S1", feats, stats, self.rule, damping_factor=0.35)
        self.assertEqual(decision.overall_status, GATE_DAMPED)
        self.assertTrue(decision.approved_for_commit)
        self.assertEqual(decision.scale_map()["GC-01"], 1.0)
        self.assertAlmostEqual(decision.scale_map()["GC-02"], 0.35)

    def test_wind_halt_crane_shard_is_quarantined(self) -> None:
        recs = [
            CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 5.0),
            CraneCycleRecord("r2", "S1", 1, "GC-02", 1, 1100, 30.0, 15.0, 20.0, 44.0, 24.5),
            CraneCycleRecord("r3", "S1", 1, "GC-02", 2, 1200, 31.0, 15.0, 20.0, 45.0, 23.0),
        ]
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        stats = self.reducer.reduce_features(feats, self.rule)
        decision = self.gate.evaluate_crane_shards("S1", feats, stats, self.rule)
        self.assertEqual(decision.scale_map()["GC-02"], 0.0)
        self.assertEqual(decision.crane_verdicts[1].status, GATE_QUARANTINED)
        self.assertTrue(decision.approved_for_commit)

    def test_all_wind_halted_shift_blocks_commit(self) -> None:
        recs = [
            CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 25.0),
        ]
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        stats = self.reducer.reduce_features(feats, self.rule)
        decision = self.gate.evaluate_crane_shards("S1", feats, stats, self.rule)
        self.assertEqual(decision.overall_status, GATE_QUARANTINED)
        self.assertFalse(decision.approved_for_commit)

    def test_stale_rule_version_fence_raises_mismatch(self) -> None:
        r_v1 = _rule(version=1)
        r_v2 = _rule(version=2)
        recs = [CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 5.0)]
        feats_v1 = self.zeroer.normalize_batch(recs, r_v1).features
        stats_v1 = self.reducer.reduce_features(feats_v1, r_v1)
        with self.assertRaises(VersionMismatchError):
            self.gate.evaluate_crane_shards("S1", feats_v1, stats_v1, r_v2)

    def test_validate_step_safety_recommends_rollback_on_divergent_weights(self) -> None:
        recs = [CraneCycleRecord("r1", "S1", 1, "GC-01", 1, 1000, 28.0, 15.0, 20.0, 42.0, 5.0)]
        feats = self.zeroer.normalize_batch(recs, self.rule).features
        stats = self.reducer.reduce_features(feats, self.rule)
        decision = self.gate.evaluate_crane_shards("S1", feats, stats, self.rule)
        bad_step = StepUpdateResult(
            shift_id="S1",
            rule_version=1,
            tariff_hash=self.rule.tariff_hash(),
            prev_weights=(0.85, 0.14, 0.06),
            raw_gradient=(0.0, 0.0, 0.0),
            clipped_gradient=(0.0, 0.0, 0.0),
            updated_weights=(math.nan, 0.14, 0.06),
            mean_loss=0.0,
            was_clipped=False,
            empty_step=False,
        )
        verdict = self.gate.validate_step_safety(decision, bad_step, self.rule)
        self.assertFalse(verdict.approved_for_commit)
        self.assertTrue(verdict.rollback_recommended)

    def test_empty_reduction_passes_cleanly(self) -> None:
        empty_acc = self.reducer.empty_accumulator("empty", self.rule)
        empty_stats = self.reducer.finalize_stats(empty_acc)
        decision = self.gate.evaluate_crane_shards("S-EMPTY", (), empty_stats, self.rule)
        self.assertEqual(decision.overall_status, GATE_PASS)
        self.assertTrue(decision.approved_for_commit)


if __name__ == "__main__":
    unittest.main()

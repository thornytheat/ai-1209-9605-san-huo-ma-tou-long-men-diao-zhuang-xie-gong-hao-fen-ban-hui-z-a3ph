from __future__ import annotations

import unittest

from gantry_shift_accum.berth_crane_intake.contracts import SLOT_PADDING, CraneCycleRecord
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.shift_grad_accum.service import ShiftGradientAccumulator
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion, VersionMismatchError


def _rule(version: int = 1, clip: float = 1.5) -> TariffRuleVersion:
    return TariffRuleVersion(
        rule_version=version,
        tariff_scale=1.0,
        hoist_efficiency_factor=0.92,
        baseline_kwh_offset=12.5,
        overload_ton_limit=65.0,
        wind_halt_mps=20.0,
        learning_rate=0.04,
        grad_clip_norm=clip,
        coeff_decay=0.005,
    )


def _records() -> list[CraneCycleRecord]:
    return [
        CraneCycleRecord("g1", "S1", 1, "GC-01", 1, 1000, 24.0, 14.0, 20.0, 42.0, 4.0),
        CraneCycleRecord("g2", "S1", 1, "GC-02", 2, 1100, 32.0, 18.0, 26.0, 51.0, 5.0),
        CraneCycleRecord("g3", "S1", 1, "GC-03", 3, 1200, 28.0, 15.0, 22.0, 45.5, 4.5),
        CraneCycleRecord("g4", "S1", 1, "GC-01", 4, 1300, 36.0, 19.0, 30.0, 58.0, 5.2),
    ]


class TestShiftGradAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.zeroer = IdleSlotZeroer()
        self.accum = ShiftGradientAccumulator()
        self.rule = _rule()
        self.base_w = (0.85, 0.14, 0.06)

    def test_single_micro_and_full_batch_equivalence(self) -> None:
        feats = self.zeroer.normalize_batch(_records(), self.rule).features

        full_buf = self.accum.create_buffer("S1", self.rule, self.base_w)
        full_buf = self.accum.accumulate_micro_batch(full_buf, feats, self.rule)
        full_step = self.accum.apply_shift_step(full_buf, self.rule)

        single_buf = self.accum.create_buffer("S1", self.rule, self.base_w)
        for feat in feats:
            single_buf = self.accum.accumulate_micro_batch(single_buf, [feat], self.rule)
        single_step = self.accum.apply_shift_step(single_buf, self.rule)

        micro_buf = self.accum.create_buffer("S1", self.rule, self.base_w)
        micro_buf = self.accum.accumulate_micro_batch(micro_buf, feats[:2], self.rule)
        micro_buf = self.accum.accumulate_micro_batch(micro_buf, feats[2:], self.rule)
        micro_step = self.accum.apply_shift_step(micro_buf, self.rule)

        self.assertEqual(full_step.updated_weights, single_step.updated_weights)
        self.assertEqual(full_step.updated_weights, micro_step.updated_weights)

    def test_merge_buffers_equals_direct_accumulation(self) -> None:
        feats = self.zeroer.normalize_batch(_records(), self.rule).features
        b1 = self.accum.accumulate_micro_batch(
            self.accum.create_buffer("S1", self.rule, self.base_w), feats[:2], self.rule
        )
        b2 = self.accum.accumulate_micro_batch(
            self.accum.create_buffer("S1", self.rule, self.base_w), feats[2:], self.rule
        )
        merged = self.accum.merge_buffers([b2, b1], self.rule)
        res_merged = self.accum.apply_shift_step(merged, self.rule)

        direct = self.accum.accumulate_micro_batch(
            self.accum.create_buffer("S1", self.rule, self.base_w), feats, self.rule
        )
        res_direct = self.accum.apply_shift_step(direct, self.rule)
        self.assertEqual(res_merged.updated_weights, res_direct.updated_weights)

    def test_padding_slots_contribute_zero_gradient(self) -> None:
        recs = _records()
        pad = CraneCycleRecord("pad", "S1", 1, "GC-04", 9, 1900, 0.0, 0.0, 0.0, 0.0, slot_kind=SLOT_PADDING)
        f1 = self.zeroer.normalize_batch(recs, self.rule).features
        f2 = self.zeroer.normalize_batch(recs + [pad], self.rule).features
        s1 = self.accum.apply_shift_step(
            self.accum.accumulate_micro_batch(self.accum.create_buffer("S1", self.rule, self.base_w), f1, self.rule),
            self.rule,
        )
        s2 = self.accum.apply_shift_step(
            self.accum.accumulate_micro_batch(self.accum.create_buffer("S1", self.rule, self.base_w), f2, self.rule),
            self.rule,
        )
        self.assertEqual(s1.updated_weights, s2.updated_weights)

    def test_gradient_clipping_bounds_large_error_step(self) -> None:
        tight_rule = _rule(clip=0.05)
        extreme = [CraneCycleRecord("x1", "S1", 1, "GC-01", 1, 1000, 50.0, 25.0, 35.0, 600.0, 4.0)]
        feats = self.zeroer.normalize_batch(extreme, tight_rule).features
        buf = self.accum.accumulate_micro_batch(
            self.accum.create_buffer("S1", tight_rule, self.base_w), feats, tight_rule
        )
        step = self.accum.apply_shift_step(buf, tight_rule)
        self.assertTrue(step.was_clipped)
        clipped_norm = sum(g * g for g in step.clipped_gradient) ** 0.5
        self.assertAlmostEqual(clipped_norm, 0.05, places=9)

    def test_empty_shift_buffer_does_not_decay_weights(self) -> None:
        empty_buf = self.accum.create_buffer("S-EMPTY", self.rule, self.base_w)
        step = self.accum.apply_shift_step(empty_buf, self.rule)
        self.assertTrue(step.empty_step)
        self.assertEqual(step.updated_weights, self.base_w)

    def test_stale_rule_buffer_isolated_and_rejected(self) -> None:
        r_v1 = _rule(version=1)
        r_v2 = _rule(version=2)
        buf_v1 = self.accum.create_buffer("S1", r_v1, self.base_w)
        buf_v2 = self.accum.create_buffer("S2", r_v2, self.base_w)
        with self.assertRaises(VersionMismatchError):
            self.accum.apply_shift_step(buf_v1, r_v2)
        retained, evicted = self.accum.isolate_stale_buffers({"S1": buf_v1, "S2": buf_v2}, r_v1)
        self.assertEqual(list(retained.keys()), ["S1"])
        self.assertEqual(evicted, ("S2",))

    def test_crane_scale_zero_damping_excludes_quarantined_crane(self) -> None:
        feats = self.zeroer.normalize_batch(_records(), self.rule).features
        buf = self.accum.create_buffer("S1", self.rule, self.base_w)
        buf = self.accum.accumulate_micro_batch(buf, feats, self.rule, crane_scales={"GC-02": 0.0})
        self.assertNotIn("GC-02", buf.crane_ids)
        self.assertEqual(buf.active_count, 3)


if __name__ == "__main__":
    unittest.main()

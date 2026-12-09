from __future__ import annotations

import unittest

from gantry_shift_accum.berth_crane_intake.contracts import ShiftHorizon
from gantry_shift_accum.coordinator import GantryShiftCoordinator
from gantry_shift_accum.crane_audit_replay.service import CraneAuditReplayer
from gantry_shift_accum.terminal_wal_ckpt.contracts import VersionMismatchError


class TestCraneAuditReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.replayer = CraneAuditReplayer()

    def test_full_parity_suite_passes_all_invariants(self) -> None:
        report = self.replayer.verify_parity_suite()
        self.assertTrue(report.all_passed, msg=str(report.to_dict()))
        self.assertGreaterEqual(len(report.cases), 6)

    def test_bench_probe_completes_within_bounded_memory(self) -> None:
        res = self.replayer.run_bench(items=300, micro_batch_size=25)
        self.assertEqual(res.items, 300)
        self.assertGreater(res.items_per_sec, 100.0)
        self.assertLess(res.peak_memory_kb, 16384.0)

    def test_coordinator_cross_module_rollback_isolates_staged_buffers(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        try:
            r1 = coord.replayer.generate_synthetic_shift("S1", 1, 9, include_idle=True)
            res1 = coord.commit_shift(
                r1, ShiftHorizon(1, 2_000_000_000_000), expected_lock_rev=0, idempotency_key="c-1"
            )
            new_rule, rev2, _ = coord.publish_rule_version(
                expected_lock_rev=res1["receipt"]["lock_rev"], tariff_scale=1.2
            )
            r2 = coord.replayer.generate_synthetic_shift("S2", 2, 6, include_idle=False)
            staged = coord.stage_micro_batch("S2-PARTIAL", r2[:3], ShiftHorizon(2, 2_000_000_000_000))
            self.assertEqual(staged.rule_version, new_rule.rule_version)
            self.assertIn("S2-PARTIAL", coord.get_state_summary()["staged_buffer_keys"])

            outcome, evicted = coord.rollback_rule_version(target_version=1, expected_lock_rev=rev2)
            self.assertEqual(evicted, ("S2-PARTIAL",))
            self.assertEqual(coord.get_state_summary()["staged_buffer_keys"], [])
            with self.assertRaises(VersionMismatchError):
                coord.accum.apply_shift_step(staged, coord.store.get_active_rule())
            self.assertEqual(outcome.restored_weights, tuple(res1["weights"]))
        finally:
            coord.close()

    def test_late_shard_retraction_matches_fresh_shift_without_retracted_crane(self) -> None:
        recs = self.replayer.generate_synthetic_shift("S-RET", 1, 15, cranes=("GC-01", "GC-02", "GC-03"))
        horizon = ShiftHorizon(1, 2_000_000_000_000)

        c_ret = GantryShiftCoordinator(":memory:")
        c_clean = GantryShiftCoordinator(":memory:")
        try:
            r_all = c_ret.commit_shift(recs, horizon, expected_lock_rev=0, idempotency_key="ret-all")
            after_ret = c_ret.retract_crane_shard(
                shift_id="S-RET",
                crane_id="GC-02",
                expected_lock_rev=r_all["receipt"]["lock_rev"],
                idempotency_key="ret-recompute",
            )
            without_gc02 = [r for r in recs if r.crane_id != "GC-02"]
            clean_res = c_clean.commit_shift(without_gc02, horizon, expected_lock_rev=0, idempotency_key="clean")
            for w_a, w_b in zip(after_ret["weights"], clean_res["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=12)
        finally:
            c_ret.close()
            c_clean.close()

    def test_micro_batch_width_sweep_invariance(self) -> None:
        recs = self.replayer.generate_synthetic_shift("S-SWEEP", 1, 21, include_idle=True)
        rule = self.replayer.default_rule()
        horizon = ShiftHorizon(1, 2_000_000_000_000)
        _, ref = self.replayer.run_mode(recs, rule, (0.85, 0.14, 0.06), horizon, "full")
        for width in (1, 2, 4, 7):
            _, step = self.replayer.run_mode(recs, rule, (0.85, 0.14, 0.06), horizon, "micro", width)
            self.assertEqual(ref.updated_weights, step.updated_weights)

    def test_bench_rejects_non_positive_items(self) -> None:
        with self.assertRaises(ValueError):
            self.replayer.run_bench(items=0)


if __name__ == "__main__":
    unittest.main()

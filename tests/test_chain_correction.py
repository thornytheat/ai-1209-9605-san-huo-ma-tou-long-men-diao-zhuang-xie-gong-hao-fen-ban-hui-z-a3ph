from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from gantry_shift_accum.berth_crane_intake.contracts import CraneCycleRecord, ShiftHorizon
from gantry_shift_accum.coordinator import GantryShiftCoordinator
from gantry_shift_accum.crane_audit_replay.service import CraneAuditReplayer
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    VersionMismatchError,
    WalStorageError,
)

HORIZON_MS = 2_000_000_000_000


def _h(seq: int) -> ShiftHorizon:
    return ShiftHorizon(seq, HORIZON_MS)


def _rec(rec: CraneCycleRecord, **kw: object) -> CraneCycleRecord:
    data = rec.to_dict()
    data.update(kw)
    return CraneCycleRecord.from_dict(data)


class TestChainCorrection(unittest.TestCase):
    def setUp(self) -> None:
        self.rep = CraneAuditReplayer()

    def _commit_chain(self, coord: GantryShiftCoordinator, shifts: list[tuple[str, int, list[CraneCycleRecord]]]) -> dict:
        rev = coord.get_state_summary()["lock_rev"]
        res = {}
        for shift_id, seq, recs in shifts:
            res = coord.commit_shift(recs, _h(seq), rev, f"chain-{shift_id}")
            rev = res["receipt"]["lock_rev"]
        return res

    def test_retract_early_shift_crane_replays_whole_chain(self) -> None:
        s1 = self.rep.generate_synthetic_shift("S1", 1, 15, cranes=("GC-01", "GC-02", "GC-03"), seed=7)
        s2 = self.rep.generate_synthetic_shift("S2", 2, 12, cranes=("GC-01", "GC-02", "GC-03"), seed=8)
        s3 = self.rep.generate_synthetic_shift("S3", 3, 12, cranes=("GC-01", "GC-02", "GC-03"), seed=9)

        ref = GantryShiftCoordinator(":memory:")
        got = GantryShiftCoordinator(":memory:")
        try:
            self._commit_chain(ref, [("S1", 1, [r for r in s1 if r.crane_id != "GC-02"]),
                                     ("S2", 2, s2), ("S3", 3, s3)])
            ref_state = ref.get_state_summary()

            g1 = got.commit_shift(s1, _h(1), 0, "g1")
            g2 = got.commit_shift(s2, _h(2), g1["receipt"]["lock_rev"], "g2")
            g3 = got.commit_shift(s3, _h(3), g2["receipt"]["lock_rev"], "g3")
            rev_before = g3["receipt"]["lock_rev"]
            ret = got.retract_crane_shard("S1", "GC-02", rev_before, "g-ret")
            got_state = got.get_state_summary()

            for w_a, w_b in zip(got_state["weights"], ref_state["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=9)
            ref_map = {c["shift_id"]: c for c in ref_state["committed_shifts"]}
            got_map = {c["shift_id"]: c for c in got_state["committed_shifts"]}
            for sid in ("S1", "S2", "S3"):
                for w_a, w_b in zip(got_map[sid]["weights"], ref_map[sid]["weights"]):
                    self.assertAlmostEqual(w_a, w_b, places=9, msg=f"{sid} coefficients diverge")
                self.assertAlmostEqual(
                    got_map[sid]["mean_kwh_per_ton"], ref_map[sid]["mean_kwh_per_ton"], places=6,
                    msg=f"{sid} energy stats diverge",
                )
            # the whole correction is exactly one accounting pass
            self.assertEqual(got_state["lock_rev"], rev_before + 1)
            self.assertEqual(ret["receipt"]["lock_rev"], rev_before + 1)
            self.assertEqual(
                got_state["retracted_shards"],
                [{"shift_id": "S1", "crane_id": "GC-02", "rule_version": 1}],
            )
        finally:
            ref.close()
            got.close()

    def test_retraction_is_idempotent_and_durable_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ledger.sqlite"
            s1 = self.rep.generate_synthetic_shift("S1", 1, 12, seed=21)
            s2 = self.rep.generate_synthetic_shift("S2", 2, 9, seed=22)
            coord = GantryShiftCoordinator(db)
            r1 = coord.commit_shift(s1, _h(1), 0, "k1")
            r2 = coord.commit_shift(s2, _h(2), r1["receipt"]["lock_rev"], "k2")
            ret = coord.retract_crane_shard("S1", "GC-02", r2["receipt"]["lock_rev"], "ret-key")
            snap = coord.get_state_summary()
            coord.close()

            # restart: the official ledger reflects exactly one complete accounting
            coord2 = GantryShiftCoordinator(db)
            snap2 = coord2.get_state_summary()
            self.assertEqual(snap2["weights"], snap["weights"])
            self.assertEqual([c["shift_id"] for c in snap2["committed_shifts"]], ["S1", "S2"])
            self.assertEqual(snap2["lock_rev"], snap["lock_rev"])

            # retry with the same key returns the stored receipt without re-applying
            retry = coord2.retract_crane_shard("S1", "GC-02", snap2["lock_rev"], "ret-key")
            self.assertTrue(retry["deduplicated"])
            self.assertEqual(retry["lock_rev"], ret["lock_rev"])
            self.assertEqual(coord2.get_state_summary()["lock_rev"], snap2["lock_rev"])

            # same key bound to a different payload is rejected
            with self.assertRaises(IdempotencyConflictError):
                coord2.retract_crane_shard("S1", "GC-03", snap2["lock_rev"], "ret-key")
            # stale lock revision is rejected
            with self.assertRaises(OptimisticLockConflictError):
                coord2.retract_crane_shard("S2", "GC-01", 0, "ret-key-stale")
            # unknown shift is rejected
            with self.assertRaises(WalStorageError):
                coord2.retract_crane_shard("NOPE", "GC-01", snap2["lock_rev"], "ret-key-nope")
            coord2.close()

    def test_late_rereport_matches_clean_full_shift_verification(self) -> None:
        s1 = self.rep.generate_synthetic_shift("S1", 1, 12, cranes=("GC-01", "GC-02"), seed=31)
        late = [
            _rec(r, record_id=f"LATE-{r.record_id}", cycle_seq=500 + i)
            for i, r in enumerate(self.rep.generate_synthetic_shift("S1", 1, 4, cranes=("GC-03",), seed=99))
        ]
        s2 = self.rep.generate_synthetic_shift("S2", 2, 9, seed=32)

        ref = GantryShiftCoordinator(":memory:")
        got = GantryShiftCoordinator(":memory:")
        try:
            self._commit_chain(ref, [("S1", 1, s1 + late), ("S2", 2, s2)])
            ref_state = ref.get_state_summary()

            g1 = got.commit_shift(s1, _h(1), 0, "g1")
            g2 = got.commit_shift(s2, _h(2), g1["receipt"]["lock_rev"], "g2")
            fix = got.commit_shift(late, _h(1), g2["receipt"]["lock_rev"], "g1-late")
            self.assertTrue(fix["correction"])
            got_state = got.get_state_summary()

            for w_a, w_b in zip(got_state["weights"], ref_state["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=9)
            ref_map = {c["shift_id"]: c for c in ref_state["committed_shifts"]}
            got_map = {c["shift_id"]: c for c in got_state["committed_shifts"]}
            for sid in ("S1", "S2"):
                for w_a, w_b in zip(got_map[sid]["weights"], ref_map[sid]["weights"]):
                    self.assertAlmostEqual(w_a, w_b, places=9, msg=f"{sid} coefficients diverge")
        finally:
            ref.close()
            got.close()

    def test_out_of_order_late_shift_inserts_into_chain(self) -> None:
        s1 = self.rep.generate_synthetic_shift("S1", 1, 9, seed=41)
        s2 = self.rep.generate_synthetic_shift("S2", 2, 9, seed=42)
        s3 = self.rep.generate_synthetic_shift("S3", 3, 9, seed=43)
        ref = GantryShiftCoordinator(":memory:")
        got = GantryShiftCoordinator(":memory:")
        try:
            self._commit_chain(ref, [("S1", 1, s1), ("S2", 2, s2), ("S3", 3, s3)])
            ref_w = ref.get_state_summary()["weights"]

            g = got.commit_shift(s1, _h(1), 0, "g1")
            g = got.commit_shift(s3, _h(3), g["receipt"]["lock_rev"], "g3")
            g = got.commit_shift(s2, _h(2), g["receipt"]["lock_rev"], "g2")
            got_w = got.get_state_summary()["weights"]
            for w_a, w_b in zip(got_w, ref_w):
                self.assertAlmostEqual(w_a, w_b, places=9)
        finally:
            ref.close()
            got.close()

    def test_unverifiable_shifts_flagged_stale_and_healed_by_rereport(self) -> None:
        s1 = self.rep.generate_synthetic_shift("S1", 1, 9, seed=51)
        s2 = self.rep.generate_synthetic_shift("S2", 2, 9, seed=52)
        s3 = self.rep.generate_synthetic_shift("S3", 3, 9, seed=53)
        coord = GantryShiftCoordinator(":memory:")
        try:
            r1 = coord.commit_shift(s1, _h(1), 0, "t5-1")
            r2 = coord.commit_shift(s2, _h(2), r1["receipt"]["lock_rev"], "t5-2")
            r3 = coord.commit_shift(s3, _h(3), r2["receipt"]["lock_rev"], "t5-3")
            # simulate a correction whose source data cannot be fully produced
            coord.store._conn.execute("DELETE FROM shift_shard_records WHERE shift_id = 'S2'")
            ret = coord.retract_crane_shard("S1", "GC-01", r3["receipt"]["lock_rev"], "t5-ret")
            state = coord.get_state_summary()
            committed = {c["shift_id"]: c for c in state["committed_shifts"]}
            isolated = {c["shift_id"]: c for c in state["isolated_shifts"]}
            self.assertIn("S1", committed)
            self.assertTrue(committed["S1"]["trustworthy"])
            self.assertIn("S2", isolated)
            self.assertEqual(isolated["S2"]["status"], "STALE")
            self.assertFalse(isolated["S2"]["trustworthy"])
            self.assertIn("S3", committed)
            self.assertIn("S2", ret["stale_shifts"])

            # unaffected new shifts keep settling on the corrected ledger
            s4 = self.rep.generate_synthetic_shift("S4", 4, 9, seed=54)
            r4 = coord.commit_shift(s4, _h(4), state["lock_rev"], "t5-4")
            self.assertEqual(r4["receipt"]["status"], "COMMITTED")

            # once the missing records are re-reported, the stale account heals
            coord.commit_shift(s2, _h(2), r4["receipt"]["lock_rev"], "t5-2-heal")
            committed2 = {c["shift_id"]: c for c in coord.get_state_summary()["committed_shifts"]}
            self.assertIn("S2", committed2)
        finally:
            coord.close()

    def test_full_retraction_of_only_crane_retires_shift(self) -> None:
        s1 = self.rep.generate_synthetic_shift("S1", 1, 8, cranes=("GC-01",), seed=61)
        s2 = self.rep.generate_synthetic_shift("S2", 2, 8, cranes=("GC-01", "GC-02"), seed=62)
        ref = GantryShiftCoordinator(":memory:")
        got = GantryShiftCoordinator(":memory:")
        try:
            r_ref = ref.commit_shift(s2, _h(2), 0, "ref-s2")
            g1 = got.commit_shift(s1, _h(1), 0, "g1")
            g2 = got.commit_shift(s2, _h(2), g1["receipt"]["lock_rev"], "g2")
            ret = got.retract_crane_shard("S1", "GC-01", g2["receipt"]["lock_rev"], "g-ret")
            state = got.get_state_summary()
            self.assertTrue(ret["shift_fully_retracted"])
            self.assertNotIn("S1", [c["shift_id"] for c in state["committed_shifts"]])
            self.assertIn("S1", [c["shift_id"] for c in state["isolated_shifts"]])
            for w_a, w_b in zip(state["weights"], r_ref["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=9)
        finally:
            ref.close()
            got.close()

    def test_rollback_restores_only_target_version_coefficients(self) -> None:
        s1 = self.rep.generate_synthetic_shift("A1", 1, 9, seed=11)
        s2 = self.rep.generate_synthetic_shift("A2", 2, 9, seed=12)
        s3 = self.rep.generate_synthetic_shift("A3", 3, 9, seed=13)
        coord = GantryShiftCoordinator(":memory:")
        try:
            r1 = coord.commit_shift(s1, _h(1), 0, "rb-1")
            _, rev2, _ = coord.publish_rule_version(expected_lock_rev=r1["receipt"]["lock_rev"], tariff_scale=1.2)
            r2 = coord.commit_shift(s2, _h(2), rev2, "rb-2")
            rb1, _ = coord.rollback_rule_version(1, r2["receipt"]["lock_rev"])
            _, rev3, _ = coord.publish_rule_version(expected_lock_rev=rb1.lock_rev, tariff_scale=1.35)
            r3 = coord.commit_shift(s3, _h(3), rev3, "rb-3")
            rb2, _ = coord.rollback_rule_version(2, r3["receipt"]["lock_rev"])
            # v2's own fixed coefficients are restored, never v1's
            for w_a, w_b in zip(rb2.restored_weights, r2["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=12)
            self.assertEqual(rb2.reactivated_checkpoints, 1)
            state = coord.get_state_summary()
            self.assertEqual(
                sorted(c["shift_id"] for c in state["committed_shifts"]),
                ["A1", "A2"],
            )
        finally:
            coord.close()

    def test_concurrent_rollback_and_correction_single_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ledger.sqlite"
            s1 = self.rep.generate_synthetic_shift("S1", 1, 9, seed=71)
            s2 = self.rep.generate_synthetic_shift("S2", 2, 9, seed=72)
            coord = GantryShiftCoordinator(db)
            r1 = coord.commit_shift(s1, _h(1), 0, "c1")
            _, rev2, _ = coord.publish_rule_version(expected_lock_rev=r1["receipt"]["lock_rev"], tariff_scale=1.15)
            r2 = coord.commit_shift(s2, _h(2), rev2, "c2")
            coord.close()

            ca, cb = GantryShiftCoordinator(db), GantryShiftCoordinator(db)
            rev = r2["receipt"]["lock_rev"]
            results: dict[str, str] = {}

            def do_rollback() -> None:
                try:
                    ca.rollback_rule_version(1, rev)
                    results["rollback"] = "ok"
                except (OptimisticLockConflictError, VersionMismatchError):
                    results["rollback"] = "conflict"

            def do_retract() -> None:
                try:
                    cb.retract_crane_shard("S2", "GC-01", rev, "race-ret")
                    results["retract"] = "ok"
                except (OptimisticLockConflictError, VersionMismatchError):
                    results["retract"] = "conflict"

            ta = threading.Thread(target=do_rollback)
            tb = threading.Thread(target=do_retract)
            ta.start()
            tb.start()
            ta.join()
            tb.join()
            self.assertEqual(sorted(results.values()), ["conflict", "ok"])

            verifier = GantryShiftCoordinator(db)
            state = verifier.get_state_summary()
            self.assertEqual(state["lock_rev"], rev + 1)
            verifier.close()
            ca.close()
            cb.close()

    def test_gate_alerts_match_clean_verification_after_retraction(self) -> None:
        normal = self.rep.generate_synthetic_shift("SG", 1, 8, cranes=("GC-01",), seed=81)
        overload = [
            CraneCycleRecord(
                f"OV-{i}", "SG", 1, "GC-09", 100 + i, 1_733_700_000_000 + i * 15000,
                90.0, 14.0, 22.0, 200.0, 5.0, "ACTIVE", True,
            )
            for i in range(4)
        ]
        ref = GantryShiftCoordinator(":memory:")
        got = GantryShiftCoordinator(":memory:")
        try:
            r_ref = ref.commit_shift(normal, _h(1), 0, "ref")
            g = got.commit_shift(normal + overload, _h(1), 0, "g1")
            self.assertIn(g["gate_status"], ("DAMPED", "QUARANTINED"))
            ret = got.retract_crane_shard("SG", "GC-09", g["receipt"]["lock_rev"], "g-ret")
            self.assertEqual(ret["gate_status"], r_ref["gate_status"])
            for w_a, w_b in zip(ret["weights"], r_ref["weights"]):
                self.assertAlmostEqual(w_a, w_b, places=9)
        finally:
            ref.close()
            got.close()

    def test_empty_commit_leaves_no_chain_checkpoint(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        try:
            res = coord.commit_shift([], _h(1), 0, "empty-1")
            self.assertEqual(res["active_cycles"], 0)
            state = coord.get_state_summary()
            self.assertEqual(state["committed_shifts"], [])
            self.assertEqual(state["lock_rev"], 0)
            # a real shift afterwards is a plain tail commit, not a correction
            s1 = self.rep.generate_synthetic_shift("S1", 1, 6, seed=91)
            r1 = coord.commit_shift(s1, _h(1), res["receipt"]["lock_rev"], "real-1")
            self.assertNotIn("correction", r1)
            self.assertEqual([c["shift_id"] for c in coord.get_state_summary()["committed_shifts"]], ["S1"])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()

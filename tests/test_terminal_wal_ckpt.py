from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    VersionMismatchError,
    VersionNotFoundError,
)
from gantry_shift_accum.terminal_wal_ckpt.service import TerminalWalStore


class TestTerminalWalCkpt(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wal_test.sqlite"
            store = TerminalWalStore(db_path=db_path)
            try:
                mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
            finally:
                store.close()

    def test_optimistic_lock_conflict_on_stale_expected_rev(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            rule, rev1 = store.publish_rule_version(1.05, 0.9, 11.0, 65.0, 20.0, 0.04, 1.5, 0.005, expected_lock_rev=0)
            self.assertEqual(rule.rule_version, 2)
            self.assertEqual(rev1, 1)
            with self.assertRaises(OptimisticLockConflictError):
                store.publish_rule_version(1.1, 0.9, 11.0, 65.0, 20.0, 0.04, 1.5, 0.005, expected_lock_rev=0)
        finally:
            store.close()

    def test_idempotency_key_deduplicates_identical_commit_and_rejects_mismatch(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            rule = store.get_active_rule()
            r1 = store.commit_shift_checkpoint(
                shift_id="S1",
                shift_seq=1,
                rule_version=rule.rule_version,
                tariff_hash=rule.tariff_hash(),
                active_cycles=4,
                total_tonnage=100.0,
                mean_kwh_per_ton=1.5,
                new_weights=(0.86, 0.14, 0.06),
                shard_payloads={"GC-01": []},
                expected_lock_rev=0,
                idempotency_key="idem-s1",
            )
            self.assertFalse(r1.deduplicated)
            self.assertEqual(r1.lock_rev, 1)

            r1_dup = store.commit_shift_checkpoint(
                shift_id="S1",
                shift_seq=1,
                rule_version=rule.rule_version,
                tariff_hash=rule.tariff_hash(),
                active_cycles=4,
                total_tonnage=100.0,
                mean_kwh_per_ton=1.5,
                new_weights=(0.86, 0.14, 0.06),
                shard_payloads={"GC-01": []},
                expected_lock_rev=99,
                idempotency_key="idem-s1",
            )
            self.assertTrue(r1_dup.deduplicated)
            self.assertEqual(r1_dup.lock_rev, 1)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_shift_checkpoint(
                    shift_id="S1",
                    shift_seq=1,
                    rule_version=rule.rule_version,
                    tariff_hash=rule.tariff_hash(),
                    active_cycles=5,
                    total_tonnage=125.0,
                    mean_kwh_per_ton=1.5,
                    new_weights=(0.87, 0.14, 0.06),
                    shard_payloads={"GC-01": []},
                    expected_lock_rev=1,
                    idempotency_key="idem-s1",
                )
        finally:
            store.close()

    def test_rollback_isolates_newer_checkpoints_and_restores_prior_weights(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            r1 = store.get_active_rule()
            c1 = store.commit_shift_checkpoint(
                "S1", 1, r1.rule_version, r1.tariff_hash(), 3, 75.0, 1.4, (0.83, 0.13, 0.05), {"GC-01": []}, 0, "k1"
            )
            r2, rev2 = store.publish_rule_version(1.2, 0.88, 10.0, 65.0, 20.0, 0.04, 1.5, 0.005, c1.lock_rev)
            c2 = store.commit_shift_checkpoint(
                "S2", 2, r2.rule_version, r2.tariff_hash(), 3, 80.0, 1.7, (0.99, 0.21, 0.09), {"GC-01": []}, rev2, "k2"
            )
            outcome = store.rollback_rule_version(1, expected_lock_rev=c2.lock_rev, reason="drift")
            self.assertEqual(outcome.target_version, 1)
            self.assertEqual(outcome.isolated_checkpoints, 1)
            self.assertEqual(outcome.restored_weights, (0.83, 0.13, 0.05))
            state = store.get_state()
            self.assertEqual(state.active_rule.rule_version, 1)
            self.assertEqual([c.shift_id for c in state.committed_shifts], ["S1"])
            self.assertEqual([c.shift_id for c in state.isolated_shifts], ["S2"])
        finally:
            store.close()

    def test_version_mismatch_rejects_stale_commit(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            r1 = store.get_active_rule()
            _, rev = store.publish_rule_version(1.1, 0.9, 10.0, 65.0, 20.0, 0.04, 1.5, 0.005, expected_lock_rev=0)
            with self.assertRaises(VersionMismatchError):
                store.commit_shift_checkpoint(
                    "S1", 1, r1.rule_version, r1.tariff_hash(), 2, 50.0, 1.4, (0.85, 0.14, 0.06), {}, rev, "stale"
                )
        finally:
            store.close()

    def test_rollback_missing_version_raises_not_found(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            with self.assertRaises(VersionNotFoundError):
                store.rollback_rule_version(99, expected_lock_rev=0)
        finally:
            store.close()

    def test_mark_shard_retracted_returns_remaining_active_shards(self) -> None:
        store = TerminalWalStore(":memory:")
        try:
            r1 = store.get_active_rule()
            payloads = {
                "GC-01": [{"record_id": "a1"}],
                "GC-02": [{"record_id": "b1"}],
            }
            rec = store.commit_shift_checkpoint(
                "S1", 1, r1.rule_version, r1.tariff_hash(), 2, 50.0, 1.4, (0.84, 0.14, 0.06), payloads, 0, "k-ret"
            )
            new_rev, remaining = store.mark_shard_retracted("S1", "GC-02", r1.rule_version, rec.lock_rev)
            self.assertEqual(new_rev, rec.lock_rev + 1)
            self.assertEqual(remaining, [{"record_id": "a1"}])
            self.assertTrue(store.is_shard_retracted("S1", "GC-02", r1.rule_version))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

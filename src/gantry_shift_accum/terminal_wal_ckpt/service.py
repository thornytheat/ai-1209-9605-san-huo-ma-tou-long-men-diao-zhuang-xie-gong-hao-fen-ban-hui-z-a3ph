from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .contracts import (
    IdempotencyConflictError,
    LedgerReceipt,
    OptimisticLockConflictError,
    RollbackOutcome,
    ShiftCheckpoint,
    TariffRuleVersion,
    TerminalLedgerState,
    VersionMismatchError,
    VersionNotFoundError,
    WalStorageError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tariff_rule_versions (
    rule_version INTEGER PRIMARY KEY, tariff_scale REAL NOT NULL,
    hoist_efficiency_factor REAL NOT NULL, baseline_kwh_offset REAL NOT NULL,
    overload_ton_limit REAL NOT NULL, wind_halt_mps REAL NOT NULL,
    learning_rate REAL NOT NULL, grad_clip_norm REAL NOT NULL,
    coeff_decay REAL NOT NULL, tariff_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL, created_at_ms INTEGER NOT NULL, notes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1), lock_rev INTEGER NOT NULL,
    active_rule_version INTEGER NOT NULL, w_ton REAL NOT NULL,
    w_lift REAL NOT NULL, w_travel REAL NOT NULL, updated_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shift_checkpoints (
    shift_id TEXT NOT NULL, rule_version INTEGER NOT NULL, shift_seq INTEGER NOT NULL,
    tariff_hash TEXT NOT NULL, active_cycles INTEGER NOT NULL, total_tonnage REAL NOT NULL,
    mean_kwh_per_ton REAL NOT NULL, w_ton REAL NOT NULL, w_lift REAL NOT NULL,
    w_travel REAL NOT NULL, status TEXT NOT NULL, lock_rev INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL, PRIMARY KEY (shift_id, rule_version)
);
CREATE TABLE IF NOT EXISTS commit_idempotency (
    idempotency_key TEXT PRIMARY KEY, payload_hash TEXT NOT NULL, shift_id TEXT NOT NULL,
    rule_version INTEGER NOT NULL, lock_rev INTEGER NOT NULL, w_ton REAL NOT NULL,
    w_lift REAL NOT NULL, w_travel REAL NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shift_shard_records (
    shift_id TEXT NOT NULL, crane_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL, status TEXT NOT NULL,
    PRIMARY KEY (shift_id, crane_id, rule_version)
);
CREATE TABLE IF NOT EXISTS retracted_shards (
    shift_id TEXT NOT NULL, crane_id TEXT NOT NULL, rule_version INTEGER NOT NULL,
    reason TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL,
    PRIMARY KEY (shift_id, crane_id, rule_version)
);
"""


class TerminalWalStore:
    """SQLite WAL ledger for tariff versions, shift checkpoints, and rollback isolation."""

    def __init__(self, db_path: str | Path = ":memory:", defaults: dict[str, Any] | None = None) -> None:
        self._db_path = str(db_path)
        self._defaults = defaults or {}
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._conn.executescript(_SCHEMA_SQL)
        self._seed_initial_state()

    def _configure_wal(self) -> None:
        timeout_ms = int(self._defaults.get("wal_busy_timeout_ms", 5000))
        self._conn.execute(f"PRAGMA busy_timeout={timeout_ms};")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")

    def _default_weights(self) -> tuple[float, float, float]:
        w = self._defaults.get("initial_weights", [0.85, 0.14, 0.06])
        return (float(w[0]), float(w[1]), float(w[2]))

    def _seed_initial_state(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone() is not None:
                self._conn.execute("COMMIT;")
                return
            init_ver = int(self._defaults.get("initial_rule_version", 1))
            rule = TariffRuleVersion(
                rule_version=init_ver,
                tariff_scale=float(self._defaults.get("tariff_scale", 1.0)),
                hoist_efficiency_factor=float(self._defaults.get("hoist_efficiency_factor", 0.92)),
                baseline_kwh_offset=float(self._defaults.get("baseline_kwh_offset", 12.5)),
                overload_ton_limit=float(self._defaults.get("overload_ton_limit", 65.0)),
                wind_halt_mps=float(self._defaults.get("wind_halt_mps", 20.0)),
                learning_rate=float(self._defaults.get("learning_rate", 0.04)),
                grad_clip_norm=float(self._defaults.get("grad_clip_norm", 1.5)),
                coeff_decay=float(self._defaults.get("coeff_decay", 0.005)),
                is_active=True,
                created_at_ms=_now_ms(),
                notes="initial calibration",
            )
            self._insert_rule(rule)
            w = self._default_weights()
            self._conn.execute(
                "INSERT INTO ledger_meta (id, lock_rev, active_rule_version, w_ton, w_lift, w_travel, updated_at_ms) "
                "VALUES (1, 0, ?, ?, ?, ?, ?)",
                (init_ver, w[0], w[1], w[2], _now_ms()),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def _insert_rule(self, r: TariffRuleVersion) -> None:
        self._conn.execute(
            "INSERT INTO tariff_rule_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                r.rule_version, r.tariff_scale, r.hoist_efficiency_factor, r.baseline_kwh_offset,
                r.overload_ton_limit, r.wind_halt_mps, r.learning_rate, r.grad_clip_norm,
                r.coeff_decay, r.tariff_hash(), 1 if r.is_active else 0, r.created_at_ms, r.notes,
            ),
        )

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> TariffRuleVersion:
        return TariffRuleVersion(
            rule_version=int(row["rule_version"]), tariff_scale=float(row["tariff_scale"]),
            hoist_efficiency_factor=float(row["hoist_efficiency_factor"]),
            baseline_kwh_offset=float(row["baseline_kwh_offset"]),
            overload_ton_limit=float(row["overload_ton_limit"]), wind_halt_mps=float(row["wind_halt_mps"]),
            learning_rate=float(row["learning_rate"]), grad_clip_norm=float(row["grad_clip_norm"]),
            coeff_decay=float(row["coeff_decay"]), is_active=bool(row["is_active"]),
            created_at_ms=int(row["created_at_ms"]), notes=str(row["notes"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> ShiftCheckpoint:
        return ShiftCheckpoint(
            shift_id=str(row["shift_id"]), shift_seq=int(row["shift_seq"]),
            rule_version=int(row["rule_version"]), tariff_hash=str(row["tariff_hash"]),
            active_cycles=int(row["active_cycles"]), total_tonnage=float(row["total_tonnage"]),
            mean_kwh_per_ton=float(row["mean_kwh_per_ton"]),
            weights=(float(row["w_ton"]), float(row["w_lift"]), float(row["w_travel"])),
            status=str(row["status"]), lock_rev=int(row["lock_rev"]), updated_at_ms=int(row["updated_at_ms"]),
        )

    def get_active_rule(self) -> TariffRuleVersion:
        row = self._conn.execute(
            "SELECT r.* FROM tariff_rule_versions r JOIN ledger_meta m ON r.rule_version = m.active_rule_version WHERE m.id = 1"
        ).fetchone()
        if row is None:
            raise VersionNotFoundError("Active tariff rule version is missing from ledger")
        return self._row_to_rule(row)

    def get_rule(self, version: int) -> TariffRuleVersion:
        row = self._conn.execute("SELECT * FROM tariff_rule_versions WHERE rule_version = ?", (int(version),)).fetchone()
        if row is None:
            raise VersionNotFoundError(f"Rule version {version} not found")
        return self._row_to_rule(row)

    def get_state(self) -> TerminalLedgerState:
        meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
        if meta is None:
            raise WalStorageError("Ledger metadata missing")
        active_rule = self.get_rule(int(meta["active_rule_version"]))
        committed = tuple(
            self._row_to_checkpoint(r)
            for r in self._conn.execute(
                "SELECT * FROM shift_checkpoints WHERE status = 'COMMITTED' ORDER BY shift_seq ASC, shift_id ASC"
            ).fetchall()
        )
        isolated = tuple(
            self._row_to_checkpoint(r)
            for r in self._conn.execute(
                "SELECT * FROM shift_checkpoints WHERE status != 'COMMITTED' ORDER BY shift_seq ASC, shift_id ASC"
            ).fetchall()
        )
        retracted = tuple(
            (str(r["shift_id"]), str(r["crane_id"]), int(r["rule_version"]))
            for r in self._conn.execute(
                "SELECT shift_id, crane_id, rule_version FROM retracted_shards ORDER BY shift_id, crane_id"
            ).fetchall()
        )
        return TerminalLedgerState(
            active_rule=active_rule, lock_rev=int(meta["lock_rev"]),
            weights=(float(meta["w_ton"]), float(meta["w_lift"]), float(meta["w_travel"])),
            committed_shifts=committed, isolated_shifts=isolated, retracted_shards=retracted,
        )

    def publish_rule_version(
        self, tariff_scale: float, hoist_efficiency_factor: float, baseline_kwh_offset: float,
        overload_ton_limit: float, wind_halt_mps: float, learning_rate: float,
        grad_clip_norm: float, coeff_decay: float, expected_lock_rev: int, notes: str = "",
    ) -> tuple[TariffRuleVersion, int]:
        if tariff_scale <= 0.0 or hoist_efficiency_factor <= 0.0:
            raise WalStorageError("tariff_scale and hoist_efficiency_factor must be positive")
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            cur_rev = int(self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(f"Lock conflict on publish: expected {expected_lock_rev}, actual {cur_rev}")
            next_ver = int(self._conn.execute("SELECT MAX(rule_version) AS mv FROM tariff_rule_versions").fetchone()["mv"] or 0) + 1
            self._conn.execute("UPDATE tariff_rule_versions SET is_active = 0 WHERE is_active = 1")
            new_rule = TariffRuleVersion(
                rule_version=next_ver, tariff_scale=float(tariff_scale),
                hoist_efficiency_factor=float(hoist_efficiency_factor), baseline_kwh_offset=float(baseline_kwh_offset),
                overload_ton_limit=float(overload_ton_limit), wind_halt_mps=float(wind_halt_mps),
                learning_rate=float(learning_rate), grad_clip_norm=float(grad_clip_norm),
                coeff_decay=float(coeff_decay), is_active=True, created_at_ms=_now_ms(), notes=notes,
            )
            self._insert_rule(new_rule)
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev = ?, active_rule_version = ?, updated_at_ms = ? WHERE id = 1",
                (new_rev, next_ver, _now_ms()),
            )
            self._conn.execute("COMMIT;")
            return new_rule, new_rev
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @staticmethod
    def compute_payload_hash(payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def commit_shift_checkpoint(
        self, shift_id: str, shift_seq: int, rule_version: int, tariff_hash: str,
        active_cycles: int, total_tonnage: float, mean_kwh_per_ton: float,
        new_weights: tuple[float, float, float], shard_payloads: dict[str, list[dict[str, Any]]],
        expected_lock_rev: int, idempotency_key: str,
    ) -> LedgerReceipt:
        payload_digest = self.compute_payload_hash({
            "shift_id": shift_id, "shift_seq": shift_seq, "rule_version": rule_version,
            "tariff_hash": tariff_hash, "active_cycles": active_cycles,
            "total_tonnage": round(float(total_tonnage), 10),
            "weights": [round(float(w), 12) for w in new_weights], "shards": sorted(shard_payloads.keys()),
        })
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT * FROM commit_idempotency WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_digest:
                    raise IdempotencyConflictError(f"Idempotency key '{idempotency_key}' already bound to a different payload")
                receipt = LedgerReceipt(
                    idempotency_key=idempotency_key, payload_hash=str(existing["payload_hash"]),
                    shift_id=str(existing["shift_id"]), rule_version=int(existing["rule_version"]),
                    lock_rev=int(existing["lock_rev"]),
                    weights=(float(existing["w_ton"]), float(existing["w_lift"]), float(existing["w_travel"])),
                    deduplicated=True, status=str(existing["status"]),
                )
                self._conn.execute("COMMIT;")
                return receipt

            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            cur_rev, active_ver = int(meta["lock_rev"]), int(meta["active_rule_version"])
            if rule_version != active_ver:
                raise VersionMismatchError(f"Commit version {rule_version} rejected; active ledger version is {active_ver}")
            if tariff_hash != self.get_rule(active_ver).tariff_hash():
                raise VersionMismatchError("Tariff hash mismatch against active rule version")
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(f"Lock conflict on commit: expected {expected_lock_rev}, actual {cur_rev}")

            new_rev, now_ms = cur_rev + 1, _now_ms()
            self._conn.execute(
                "INSERT INTO shift_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?) "
                "ON CONFLICT(shift_id, rule_version) DO UPDATE SET "
                "shift_seq=excluded.shift_seq, tariff_hash=excluded.tariff_hash, active_cycles=excluded.active_cycles, "
                "total_tonnage=excluded.total_tonnage, mean_kwh_per_ton=excluded.mean_kwh_per_ton, "
                "w_ton=excluded.w_ton, w_lift=excluded.w_lift, w_travel=excluded.w_travel, "
                "status='COMMITTED', lock_rev=excluded.lock_rev, updated_at_ms=excluded.updated_at_ms",
                (
                    shift_id, rule_version, shift_seq, tariff_hash, active_cycles, float(total_tonnage),
                    float(mean_kwh_per_ton), float(new_weights[0]), float(new_weights[1]), float(new_weights[2]),
                    new_rev, now_ms,
                ),
            )
            for crane_id, recs in sorted(shard_payloads.items()):
                self._conn.execute(
                    "INSERT INTO shift_shard_records VALUES (?, ?, ?, ?, 'ACTIVE') "
                    "ON CONFLICT(shift_id, crane_id, rule_version) DO UPDATE SET "
                    "payload_json=excluded.payload_json, status='ACTIVE'",
                    (shift_id, crane_id, rule_version, json.dumps(recs, sort_keys=True)),
                )
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev=?, w_ton=?, w_lift=?, w_travel=?, updated_at_ms=? WHERE id=1",
                (new_rev, float(new_weights[0]), float(new_weights[1]), float(new_weights[2]), now_ms),
            )
            self._conn.execute(
                "INSERT INTO commit_idempotency VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (idempotency_key, payload_digest, shift_id, rule_version, new_rev,
                 float(new_weights[0]), float(new_weights[1]), float(new_weights[2]), now_ms),
            )
            self._conn.execute("COMMIT;")
            return LedgerReceipt(
                idempotency_key=idempotency_key, payload_hash=payload_digest, shift_id=shift_id,
                rule_version=rule_version, lock_rev=new_rev, weights=new_weights,
                deduplicated=False, status="COMMITTED",
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_rule_version(self, target_version: int, expected_lock_rev: int, reason: str = "") -> RollbackOutcome:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            cur_rev, prev_ver = int(meta["lock_rev"]), int(meta["active_rule_version"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(f"Lock conflict on rollback: expected {expected_lock_rev}, actual {cur_rev}")
            if self._conn.execute("SELECT 1 FROM tariff_rule_versions WHERE rule_version = ?", (int(target_version),)).fetchone() is None:
                raise VersionNotFoundError(f"Target rollback rule version {target_version} not found")
            if target_version > prev_ver:
                raise WalStorageError(f"Cannot roll forward from {prev_ver} to {target_version}")

            self._conn.execute("UPDATE tariff_rule_versions SET is_active = 0")
            self._conn.execute("UPDATE tariff_rule_versions SET is_active = 1 WHERE rule_version = ?", (int(target_version),))
            cur_ckpts = self._conn.execute(
                "UPDATE shift_checkpoints SET status = 'ISOLATED_ROLLBACK', updated_at_ms = ? "
                "WHERE rule_version > ? AND status = 'COMMITTED'",
                (_now_ms(), int(target_version)),
            )
            cur_shards = self._conn.execute(
                "UPDATE shift_shard_records SET status = 'ISOLATED_ROLLBACK' WHERE rule_version > ? AND status = 'ACTIVE'",
                (int(target_version),),
            )
            ckpt_row = self._conn.execute(
                "SELECT w_ton, w_lift, w_travel FROM shift_checkpoints WHERE rule_version <= ? AND status = 'COMMITTED' "
                "ORDER BY shift_seq DESC, rule_version DESC LIMIT 1",
                (int(target_version),),
            ).fetchone()
            restored = (
                (float(ckpt_row["w_ton"]), float(ckpt_row["w_lift"]), float(ckpt_row["w_travel"]))
                if ckpt_row is not None else self._default_weights()
            )
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev=?, active_rule_version=?, w_ton=?, w_lift=?, w_travel=?, updated_at_ms=? WHERE id=1",
                (new_rev, int(target_version), restored[0], restored[1], restored[2], _now_ms()),
            )
            self._conn.execute("COMMIT;")
            return RollbackOutcome(
                target_version=int(target_version), previous_version=prev_ver,
                isolated_checkpoints=cur_ckpts.rowcount, isolated_shards=cur_shards.rowcount,
                restored_weights=restored, lock_rev=new_rev,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def mark_shard_retracted(
        self, shift_id: str, crane_id: str, rule_version: int,
        expected_lock_rev: int, reason: str = "late_shard_retraction",
    ) -> tuple[int, list[dict[str, Any]]]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            cur_rev = int(self._conn.execute("SELECT lock_rev FROM ledger_meta WHERE id = 1").fetchone()["lock_rev"])
            if cur_rev != expected_lock_rev:
                raise OptimisticLockConflictError(f"Lock conflict on retract: expected {expected_lock_rev}, actual {cur_rev}")
            now_ms = _now_ms()
            self._conn.execute(
                "INSERT INTO retracted_shards VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(shift_id, crane_id, rule_version) DO UPDATE SET reason=excluded.reason, retracted_at_ms=excluded.retracted_at_ms",
                (shift_id, crane_id, rule_version, reason, now_ms),
            )
            self._conn.execute(
                "UPDATE shift_shard_records SET status = 'RETRACTED' WHERE shift_id = ? AND crane_id = ? AND rule_version = ?",
                (shift_id, crane_id, rule_version),
            )
            self._conn.execute(
                "UPDATE shift_checkpoints SET status = 'RETRACTED', updated_at_ms = ? WHERE shift_id = ? AND rule_version = ?",
                (now_ms, shift_id, rule_version),
            )
            remaining_rows = self._conn.execute(
                "SELECT payload_json FROM shift_shard_records WHERE shift_id = ? AND rule_version = ? AND status = 'ACTIVE' ORDER BY crane_id ASC",
                (shift_id, rule_version),
            ).fetchall()
            remaining_records: list[dict[str, Any]] = []
            for row in remaining_rows:
                remaining_records.extend(json.loads(str(row["payload_json"])))
            prior_ckpt = self._conn.execute(
                "SELECT w_ton, w_lift, w_travel FROM shift_checkpoints WHERE status = 'COMMITTED' AND rule_version = ? ORDER BY shift_seq DESC LIMIT 1",
                (rule_version,),
            ).fetchone()
            w_restore = (
                (float(prior_ckpt["w_ton"]), float(prior_ckpt["w_lift"]), float(prior_ckpt["w_travel"]))
                if prior_ckpt is not None else self._default_weights()
            )
            new_rev = cur_rev + 1
            self._conn.execute(
                "UPDATE ledger_meta SET lock_rev=?, w_ton=?, w_lift=?, w_travel=?, updated_at_ms=? WHERE id=1",
                (new_rev, w_restore[0], w_restore[1], w_restore[2], now_ms),
            )
            self._conn.execute("COMMIT;")
            return new_rev, remaining_records
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def is_shard_retracted(self, shift_id: str, crane_id: str, rule_version: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM retracted_shards WHERE shift_id = ? AND crane_id = ? AND rule_version = ?",
            (shift_id, crane_id, rule_version),
        ).fetchone()
        return row is not None

    def list_checkpoints(self, status: str | None = None) -> list[ShiftCheckpoint]:
        sql = "SELECT * FROM shift_checkpoints " + ("" if status is None else "WHERE status = ? ") + "ORDER BY shift_seq ASC, rule_version ASC"
        rows = self._conn.execute(sql, () if status is None else (status,)).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def close(self) -> None:
        self._conn.close()

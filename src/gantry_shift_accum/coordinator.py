from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from gantry_shift_accum.berth_crane_intake.contracts import CraneCycleRecord, ShiftHorizon
from gantry_shift_accum.berth_crane_intake.service import BerthCycleIngestor
from gantry_shift_accum.crane_audit_replay.service import CraneAuditReplayer
from gantry_shift_accum.hoist_energy_merge.service import HoistEnergyReducer
from gantry_shift_accum.idle_slot_zeroer.contracts import NormalizedCycleFeature
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.overload_berth_gate.service import OverloadBerthGate
from gantry_shift_accum.shift_grad_accum.contracts import ShiftGradBuffer
from gantry_shift_accum.shift_grad_accum.service import ShiftGradientAccumulator
from gantry_shift_accum.terminal_wal_ckpt.contracts import LedgerReceipt, RollbackOutcome, TariffRuleVersion
from gantry_shift_accum.terminal_wal_ckpt.service import TerminalWalStore


def load_defaults(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is not None and Path(config_path).is_file():
        return json.loads(Path(config_path).read_text(encoding="utf-8"))
    candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "initial_rule_version": 1, "tariff_scale": 1.0, "hoist_efficiency_factor": 0.92,
        "baseline_kwh_offset": 12.5, "overload_ton_limit": 65.0, "wind_halt_mps": 20.0,
        "learning_rate": 0.04, "grad_clip_norm": 1.5, "coeff_decay": 0.005,
        "initial_weights": [0.85, 0.14, 0.06], "default_micro_batch_size": 4,
        "shard_damping_factor": 0.35, "max_outlier_zscore": 4.5, "wal_busy_timeout_ms": 5000,
    }


class GantryShiftCoordinator:
    """Coordinates intake, zero-masking, energy reduction, gradient accumulation, gating, and WAL ckpt."""

    def __init__(self, db_path: str | Path = ":memory:", config_path: str | Path | None = None) -> None:
        self._defaults = load_defaults(config_path)
        self.store = TerminalWalStore(db_path=db_path, defaults=self._defaults)
        self.ingestor = BerthCycleIngestor()
        self.zeroer = IdleSlotZeroer()
        self.reducer = HoistEnergyReducer()
        self.accum = ShiftGradientAccumulator()
        self.gate = OverloadBerthGate()
        self.replayer = CraneAuditReplayer()
        self._staged_buffers: dict[str, ShiftGradBuffer] = {}

    def close(self) -> None:
        self.store.close()

    def get_state_summary(self) -> dict[str, Any]:
        state = self.store.get_state()
        return {
            "active_rule_version": state.active_rule.rule_version,
            "tariff_hash": state.active_rule.tariff_hash(),
            "lock_rev": state.lock_rev,
            "weights": list(state.weights),
            "staged_buffer_keys": sorted(self._staged_buffers.keys()),
            "committed_shifts": [
                {
                    "shift_id": c.shift_id, "shift_seq": c.shift_seq, "rule_version": c.rule_version,
                    "active_cycles": c.active_cycles, "total_tonnage": round(c.total_tonnage, 4),
                    "mean_kwh_per_ton": round(c.mean_kwh_per_ton, 6),
                    "weights": [round(w, 8) for w in c.weights], "status": c.status,
                }
                for c in state.committed_shifts
            ],
            "isolated_shifts": [{"shift_id": c.shift_id, "rule_version": c.rule_version, "status": c.status} for c in state.isolated_shifts],
            "retracted_shards": [{"shift_id": s, "crane_id": c, "rule_version": v} for s, c, v in state.retracted_shards],
        }

    def stage_micro_batch(self, shift_id: str, records: Iterable[CraneCycleRecord], horizon: ShiftHorizon) -> ShiftGradBuffer:
        """Stage a micro-batch into an in-memory buffer bound to the active rule version."""
        state = self.store.get_state()
        active_rule = state.active_rule
        retracted = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}
        classified = self.ingestor.classify_and_fence(records, horizon, retracted_shards=retracted)
        frame = self.zeroer.normalize_batch(list(classified.accepted) + list(classified.masked_slots), active_rule)
        buf = self._staged_buffers.get(shift_id) or self.accum.create_buffer(shift_id, active_rule, state.weights)
        updated = self.accum.accumulate_micro_batch(buf, frame.features, active_rule)
        self._staged_buffers[shift_id] = updated
        return updated

    def commit_shift(
        self, records: Iterable[CraneCycleRecord], horizon: ShiftHorizon,
        expected_lock_rev: int, idempotency_key: str, micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Run full deterministic shift reduction, gating, and optimistic WAL commit."""
        state = self.store.get_state()
        active_rule = state.active_rule
        width = micro_batch_size or int(self._defaults.get("default_micro_batch_size", 4))
        retracted = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}
        classified = self.ingestor.classify_and_fence(records, horizon, retracted_shards=retracted)
        combined = list(classified.accepted) + list(classified.masked_slots)

        if not combined:
            receipt = self.store.commit_shift_checkpoint(
                "EMPTY-SHIFT", horizon.cutoff_shift_seq, active_rule.rule_version, active_rule.tariff_hash(),
                0, 0.0, 0.0, state.weights, {}, expected_lock_rev, idempotency_key,
            )
            return {
                "receipt": self._receipt_dict(receipt), "gate_status": "PASS", "active_cycles": 0,
                "future_blocked": len(classified.future_blocked), "weights": list(receipt.weights),
            }

        shift_id, shift_seq = combined[0].shift_id, combined[0].shift_seq
        slices = self.ingestor.slice_micro_batches(combined, micro_batch_size=width)
        all_features: list[NormalizedCycleFeature] = []
        slice_accs = []
        for sl in slices:
            frame = self.zeroer.normalize_batch(sl.records, active_rule)
            all_features.extend(frame.features)
            slice_accs.append(self.reducer.accumulate_features(frame.features, active_rule, shard_id=f"s-{sl.slice_index}"))
        merged_stats = self.reducer.finalize_stats(self.reducer.merge_accumulators(slice_accs, active_rule))

        decision = self.gate.evaluate_crane_shards(
            shift_id, all_features, merged_stats, active_rule,
            damping_factor=float(self._defaults.get("shard_damping_factor", 0.35)),
            max_outlier_zscore=float(self._defaults.get("max_outlier_zscore", 4.5)),
        )
        self.gate.verify_version_fence(active_rule, merged_stats=merged_stats)

        grad_buf = self.accum.create_buffer(shift_id, active_rule, state.weights)
        crane_scales = decision.scale_map()
        for sl in slices:
            frame = self.zeroer.normalize_batch(sl.records, active_rule)
            grad_buf = self.accum.accumulate_micro_batch(grad_buf, frame.features, active_rule, crane_scales=crane_scales)
        step_res = self.accum.apply_shift_step(grad_buf, active_rule, merged_stats)
        final_decision = self.gate.validate_step_safety(decision, step_res, active_rule)

        next_weights = step_res.updated_weights if final_decision.approved_for_commit else state.weights
        shard_payloads = {cid: [r.to_dict() for r in recs] for cid, recs in self.ingestor.partition_by_crane_shard(combined).items()}
        receipt = self.store.commit_shift_checkpoint(
            shift_id, shift_seq, active_rule.rule_version, active_rule.tariff_hash(),
            merged_stats.active_count, merged_stats.total_tonnage, merged_stats.mean_kwh_per_ton,
            next_weights, shard_payloads, expected_lock_rev, idempotency_key,
        )
        self._staged_buffers.pop(shift_id, None)
        return {
            "receipt": self._receipt_dict(receipt), "gate_status": final_decision.overall_status,
            "approved_for_commit": final_decision.approved_for_commit, "active_cycles": merged_stats.active_count,
            "masked_cycles": merged_stats.masked_count, "future_blocked": len(classified.future_blocked),
            "mean_kwh_per_ton": round(merged_stats.mean_kwh_per_ton, 6), "weights": list(receipt.weights),
        }

    def publish_rule_version(
        self, expected_lock_rev: int, tariff_scale: float | None = None,
        hoist_efficiency_factor: float | None = None, baseline_kwh_offset: float | None = None,
        overload_ton_limit: float | None = None, wind_halt_mps: float | None = None,
        learning_rate: float | None = None, grad_clip_norm: float | None = None,
        coeff_decay: float | None = None, notes: str = "",
    ) -> tuple[TariffRuleVersion, int, tuple[str, ...]]:
        cur = self.store.get_active_rule()
        new_rule, new_rev = self.store.publish_rule_version(
            cur.tariff_scale if tariff_scale is None else tariff_scale,
            cur.hoist_efficiency_factor if hoist_efficiency_factor is None else hoist_efficiency_factor,
            cur.baseline_kwh_offset if baseline_kwh_offset is None else baseline_kwh_offset,
            cur.overload_ton_limit if overload_ton_limit is None else overload_ton_limit,
            cur.wind_halt_mps if wind_halt_mps is None else wind_halt_mps,
            cur.learning_rate if learning_rate is None else learning_rate,
            cur.grad_clip_norm if grad_clip_norm is None else grad_clip_norm,
            cur.coeff_decay if coeff_decay is None else coeff_decay,
            expected_lock_rev, notes,
        )
        self._staged_buffers, evicted = self.accum.isolate_stale_buffers(self._staged_buffers, new_rule)
        return new_rule, new_rev, evicted

    def rollback_rule_version(
        self, target_version: int, expected_lock_rev: int, reason: str = "operator_rollback",
    ) -> tuple[RollbackOutcome, tuple[str, ...]]:
        outcome = self.store.rollback_rule_version(target_version, expected_lock_rev, reason)
        self._staged_buffers, evicted = self.accum.isolate_stale_buffers(self._staged_buffers, self.store.get_active_rule())
        return outcome, evicted

    def retract_crane_shard(
        self, shift_id: str, crane_id: str, expected_lock_rev: int,
        idempotency_key: str, reason: str = "late_shard_retraction",
    ) -> dict[str, Any]:
        active_rule = self.store.get_active_rule()
        new_rev, remaining_raw = self.store.mark_shard_retracted(
            shift_id, crane_id, active_rule.rule_version, expected_lock_rev, reason
        )
        self._staged_buffers.pop(shift_id, None)
        if not remaining_raw:
            return {
                "shift_id": shift_id, "retracted_crane_id": crane_id, "lock_rev": new_rev,
                "recomputed": False, "weights": list(self.store.get_state().weights),
            }
        remaining_recs = [CraneCycleRecord.from_dict(r) for r in remaining_raw]
        res = self.commit_shift(
            remaining_recs,
            ShiftHorizon(max(r.shift_seq for r in remaining_recs), max(r.cycle_ts_ms for r in remaining_recs)),
            new_rev, idempotency_key,
        )
        res["recomputed"] = True
        res["retracted_crane_id"] = crane_id
        return res

    @staticmethod
    def _receipt_dict(receipt: LedgerReceipt) -> dict[str, Any]:
        return {
            "idempotency_key": receipt.idempotency_key, "shift_id": receipt.shift_id,
            "rule_version": receipt.rule_version, "lock_rev": receipt.lock_rev,
            "deduplicated": receipt.deduplicated, "status": receipt.status,
        }

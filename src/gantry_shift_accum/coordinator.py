from __future__ import annotations

import json
import threading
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
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    IdempotencyConflictError,
    LedgerReceipt,
    RollbackOutcome,
    ShiftCheckpoint,
    ShiftCorrectionEntry,
    TariffRuleVersion,
    VersionMismatchError,
    WalStorageError,
)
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
        # Serializes read-plan-apply sequences in-process; the WAL lock_rev checks
        # remain the cross-process guard. Every ledger mutation is one transaction.
        self._op_lock = threading.RLock()

    def close(self) -> None:
        self.store.close()

    def get_state_summary(self) -> dict[str, Any]:
        with self._op_lock:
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
                        "trustworthy": True,
                    }
                    for c in state.committed_shifts
                ],
                "isolated_shifts": [
                    {
                        "shift_id": c.shift_id, "rule_version": c.rule_version, "status": c.status,
                        "trustworthy": False,
                    }
                    for c in state.isolated_shifts
                ],
                "retracted_shards": [{"shift_id": s, "crane_id": c, "rule_version": v} for s, c, v in state.retracted_shards],
            }

    def stage_micro_batch(self, shift_id: str, records: Iterable[CraneCycleRecord], horizon: ShiftHorizon) -> ShiftGradBuffer:
        """Stage a micro-batch into an in-memory buffer bound to the active rule version."""
        with self._op_lock:
            state = self.store.get_state()
            active_rule = state.active_rule
            retracted = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}
            classified = self.ingestor.classify_and_fence(records, horizon, retracted_shards=retracted)
            frame = self.zeroer.normalize_batch(list(classified.accepted) + list(classified.masked_slots), active_rule)
            buf = self._staged_buffers.get(shift_id) or self.accum.create_buffer(shift_id, active_rule, state.weights)
            updated = self.accum.accumulate_micro_batch(buf, frame.features, active_rule)
            self._staged_buffers[shift_id] = updated
            return updated

    def _default_micro_batch_width(self) -> int:
        return int(self._defaults.get("default_micro_batch_size", 4))

    def _run_shift_verification(
        self,
        shift_id: str,
        combined: list[CraneCycleRecord],
        active_rule: TariffRuleVersion,
        base_weights: tuple[float, float, float],
        width: int,
    ) -> dict[str, Any]:
        """One deterministic full-shift verification pass.

        Shared by fresh tail commits and by correction replay (retraction, late
        re-report, out-of-order commit), so a recomputed shift is held to exactly
        the same energy, coefficient, and gate-alert arithmetic as a fresh one.
        """
        slices = self.ingestor.slice_micro_batches(combined, micro_batch_size=width)
        all_features: list[NormalizedCycleFeature] = []
        slice_accs = []
        frames = []
        for sl in slices:
            frame = self.zeroer.normalize_batch(sl.records, active_rule)
            frames.append(frame)
            all_features.extend(frame.features)
            slice_accs.append(self.reducer.accumulate_features(frame.features, active_rule, shard_id=f"s-{sl.slice_index}"))
        merged_stats = self.reducer.finalize_stats(self.reducer.merge_accumulators(slice_accs, active_rule))

        decision = self.gate.evaluate_crane_shards(
            shift_id, all_features, merged_stats, active_rule,
            damping_factor=float(self._defaults.get("shard_damping_factor", 0.35)),
            max_outlier_zscore=float(self._defaults.get("max_outlier_zscore", 4.5)),
        )
        self.gate.verify_version_fence(active_rule, merged_stats=merged_stats)

        grad_buf = self.accum.create_buffer(shift_id, active_rule, base_weights)
        crane_scales = decision.scale_map()
        for frame in frames:
            grad_buf = self.accum.accumulate_micro_batch(grad_buf, frame.features, active_rule, crane_scales=crane_scales)
        step_res = self.accum.apply_shift_step(grad_buf, active_rule, merged_stats)
        final_decision = self.gate.validate_step_safety(decision, step_res, active_rule)

        next_weights = step_res.updated_weights if final_decision.approved_for_commit else tuple(base_weights)
        shard_payloads = {
            cid: [r.to_dict() for r in recs]
            for cid, recs in self.ingestor.partition_by_crane_shard(combined).items()
        }
        return {
            "stats": merged_stats,
            "next_weights": tuple(next_weights),
            "gate_status": final_decision.overall_status,
            "approved_for_commit": final_decision.approved_for_commit,
            "shard_payloads": shard_payloads,
        }

    def commit_shift(
        self, records: Iterable[CraneCycleRecord], horizon: ShiftHorizon,
        expected_lock_rev: int, idempotency_key: str, micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Run full deterministic shift reduction, gating, and optimistic WAL commit.

        A shift that is new and extends the committed chain tail takes the fast
        path. Re-reports of an existing shift and late out-of-order shifts take
        the correction path: rewind to the shift's anchor, recompute it, and
        replay every later same-version shift in one atomic transaction.
        """
        with self._op_lock:
            state = self.store.get_state()
            active_rule = state.active_rule
            width = micro_batch_size or self._default_micro_batch_width()
            retracted = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}
            classified = self.ingestor.classify_and_fence(records, horizon, retracted_shards=retracted)
            combined = list(classified.accepted) + list(classified.masked_slots)

            if not combined:
                receipt = self.store.record_empty_commit(
                    "EMPTY-SHIFT", horizon.cutoff_shift_seq, active_rule.rule_version, active_rule.tariff_hash(),
                    expected_lock_rev, idempotency_key,
                )
                return {
                    "receipt": self._receipt_dict(receipt), "gate_status": "PASS", "active_cycles": 0,
                    "future_blocked": len(classified.future_blocked), "weights": list(receipt.weights),
                }

            shift_id, shift_seq = combined[0].shift_id, combined[0].shift_seq
            if any(r.shift_id != shift_id for r in combined):
                raise ValueError(
                    "commit_shift accepts records from exactly one shift per submission; "
                    f"got shift_ids {sorted({r.shift_id for r in combined})}"
                )
            existing = self.store.get_shift_checkpoint(shift_id, active_rule.rule_version)
            tail = self.store.get_chain_tail(active_rule.rule_version)
            is_correction = existing is not None or (tail is not None and (shift_seq, shift_id) < tail)

            if is_correction:
                return self._commit_shift_correction(
                    shift_id=shift_id, shift_seq=shift_seq, existing=existing,
                    combined_new=combined, horizon=horizon, active_rule=active_rule, width=width,
                    expected_lock_rev=expected_lock_rev, idempotency_key=idempotency_key,
                    future_blocked=len(classified.future_blocked),
                )

            result = self._run_shift_verification(shift_id, combined, active_rule, state.weights, width)
            receipt = self.store.commit_shift_checkpoint(
                shift_id, shift_seq, active_rule.rule_version, active_rule.tariff_hash(),
                result["stats"].active_count, result["stats"].total_tonnage, result["stats"].mean_kwh_per_ton,
                result["next_weights"], result["shard_payloads"], expected_lock_rev, idempotency_key,
                base_weights=state.weights,
            )
            self._staged_buffers.pop(shift_id, None)
            return {
                "receipt": self._receipt_dict(receipt), "gate_status": result["gate_status"],
                "approved_for_commit": result["approved_for_commit"], "active_cycles": result["stats"].active_count,
                "masked_cycles": result["stats"].masked_count, "future_blocked": len(classified.future_blocked),
                "mean_kwh_per_ton": round(result["stats"].mean_kwh_per_ton, 6), "weights": list(receipt.weights),
            }

    def _anchor_base_weights(
        self,
        active_rule: TariffRuleVersion,
        chain: list[ShiftCheckpoint],
        existing: ShiftCheckpoint | None,
        shift_seq: int,
        shift_id: str,
    ) -> tuple[float, float, float]:
        """Weights in effect immediately before the given chain position."""
        if existing is not None and existing.base_weights is not None:
            return tuple(existing.base_weights)
        prior = [c for c in chain if (c.shift_seq, c.shift_id) < (shift_seq, shift_id)]
        if prior:
            return tuple(prior[-1].weights)
        if active_rule.base_weights is not None:
            return tuple(active_rule.base_weights)
        w = self._defaults.get("initial_weights", [0.85, 0.14, 0.06])
        return (float(w[0]), float(w[1]), float(w[2]))

    def _replay_chain(
        self,
        *,
        active_rule: TariffRuleVersion,
        anchor_shift_id: str,
        anchor_shift_seq: int,
        anchor_records: list[CraneCycleRecord],
        anchor_base: tuple[float, float, float],
        width: int,
        retracted_pairs: set[tuple[str, str]],
        drop_anchor: bool,
    ) -> tuple[list[ShiftCorrectionEntry], list[str], list[str], tuple[float, float, float], dict[str, Any] | None]:
        """Recompute the anchor shift and replay every later committed same-version shift.

        Shifts whose stored shards can no longer be verified are marked STALE and
        excluded from the official chain, so the ledger keeps distinguishing
        trustworthy old accounts from unresolved ones while verifiable later
        shifts still settle. Fully retracted shifts pass weights through.
        """
        entries: list[ShiftCorrectionEntry] = []
        retired: list[str] = []
        stale: list[str] = []
        base = tuple(anchor_base)
        anchor_result: dict[str, Any] | None = None

        if drop_anchor:
            retired.append(anchor_shift_id)
        else:
            anchor_result = self._run_shift_verification(anchor_shift_id, anchor_records, active_rule, base, width)
            stats = anchor_result["stats"]
            entries.append(ShiftCorrectionEntry(
                shift_id=anchor_shift_id, shift_seq=anchor_shift_seq,
                tariff_hash=active_rule.tariff_hash(),
                active_cycles=stats.active_count, total_tonnage=stats.total_tonnage,
                mean_kwh_per_ton=stats.mean_kwh_per_ton,
                weights=tuple(anchor_result["next_weights"]), base_weights=tuple(base),
                shard_payloads=anchor_result["shard_payloads"],
            ))
            base = tuple(anchor_result["next_weights"])

        chain = self.store.list_committed_chain(active_rule.rule_version)
        later = [c for c in chain if (c.shift_seq, c.shift_id) > (anchor_shift_seq, anchor_shift_id)]
        for ckpt in later:
            shards = self.store.get_shift_shards(ckpt.shift_id, active_rule.rule_version)
            if not shards:
                # No stored payloads at all: this old account cannot be re-verified.
                # Mark it STALE and exclude it from the official chain; verifiable
                # later shifts still settle on top of the replayed base.
                stale.append(ckpt.shift_id)
                continue
            active_pairs = [
                (cid, payloads) for cid, status, payloads in shards
                if status == "ACTIVE" and (ckpt.shift_id, cid) not in retracted_pairs
            ]
            if not active_pairs:
                # Every stored shard is retracted (by this correction or earlier):
                # the shift contributes nothing and weights pass through.
                retired.append(ckpt.shift_id)
                continue
            recs = [CraneCycleRecord.from_dict(p) for _, payloads in active_pairs for p in payloads]
            if not recs:
                # Shard rows exist but carry no verifiable records.
                stale.append(ckpt.shift_id)
                continue
            horizon = ShiftHorizon(max(r.shift_seq for r in recs), max(r.cycle_ts_ms for r in recs))
            classified = self.ingestor.classify_and_fence(recs, horizon, retracted_shards=retracted_pairs)
            combined = list(classified.accepted) + list(classified.masked_slots)
            res = self._run_shift_verification(ckpt.shift_id, combined, active_rule, base, width)
            stats = res["stats"]
            entries.append(ShiftCorrectionEntry(
                shift_id=ckpt.shift_id, shift_seq=ckpt.shift_seq,
                tariff_hash=active_rule.tariff_hash(),
                active_cycles=stats.active_count, total_tonnage=stats.total_tonnage,
                mean_kwh_per_ton=stats.mean_kwh_per_ton,
                weights=tuple(res["next_weights"]), base_weights=tuple(base),
                shard_payloads=None,
            ))
            base = tuple(res["next_weights"])
        return entries, retired, stale, base, anchor_result

    def _commit_shift_correction(
        self,
        *,
        shift_id: str,
        shift_seq: int,
        existing: ShiftCheckpoint | None,
        combined_new: list[CraneCycleRecord],
        horizon: ShiftHorizon,
        active_rule: TariffRuleVersion,
        width: int,
        expected_lock_rev: int,
        idempotency_key: str,
        future_blocked: int,
    ) -> dict[str, Any]:
        """Re-report or late-shift correction: merge stored shards with the new
        submission, rewind to the shift anchor, replay the chain atomically."""
        state = self.store.get_state()
        chain = self.store.list_committed_chain(active_rule.rule_version)
        retracted_pairs = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}

        merged: dict[str, dict[str, Any]] = {}
        for crane_id, status, payloads in self.store.get_shift_shards(shift_id, active_rule.rule_version):
            if status != "ACTIVE" or (shift_id, crane_id) in retracted_pairs:
                continue
            for payload in payloads:
                merged[str(payload["record_id"])] = payload
        for rec in combined_new:
            merged[rec.record_id] = rec.to_dict()
        merged_records = [CraneCycleRecord.from_dict(p) for p in merged.values()]

        max_seq = max([horizon.cutoff_shift_seq] + [r.shift_seq for r in merged_records])
        max_ts = max([horizon.cutoff_epoch_ms] + [r.cycle_ts_ms for r in merged_records])
        classified = self.ingestor.classify_and_fence(
            merged_records, ShiftHorizon(max_seq, max_ts), retracted_shards=retracted_pairs
        )
        anchor_combined = list(classified.accepted) + list(classified.masked_slots)
        anchor_base = self._anchor_base_weights(active_rule, chain, existing, shift_seq, shift_id)

        entries, retired, stale, final_weights, anchor_result = self._replay_chain(
            active_rule=active_rule, anchor_shift_id=shift_id, anchor_shift_seq=shift_seq,
            anchor_records=anchor_combined, anchor_base=anchor_base, width=width,
            retracted_pairs=retracted_pairs, drop_anchor=False,
        )
        assert anchor_result is not None  # drop_anchor is always False here
        anchor_entry = entries[0]
        digest = self.store.compute_payload_hash({
            "shift_id": shift_id, "shift_seq": shift_seq, "rule_version": active_rule.rule_version,
            "tariff_hash": active_rule.tariff_hash(), "active_cycles": anchor_entry.active_cycles,
            "total_tonnage": round(float(anchor_entry.total_tonnage), 10),
            "weights": [round(float(w), 12) for w in anchor_entry.weights],
            "shards": sorted(anchor_result["shard_payloads"].keys()),
        })
        receipt = self.store.apply_shift_correction(
            rule_version=active_rule.rule_version,
            expected_lock_rev=expected_lock_rev,
            idempotency_key=idempotency_key,
            request_digest=digest,
            receipt_shift_id=shift_id,
            final_weights=final_weights,
            retractions=(),
            recomputed=tuple(entries),
            retired_shift_ids=tuple(retired),
            stale_shift_ids=tuple(stale),
        )
        self._drop_staged_buffers([shift_id] + [e.shift_id for e in entries] + retired + stale)
        stats = anchor_result["stats"]
        return {
            "receipt": self._receipt_dict(receipt), "gate_status": anchor_result["gate_status"],
            "approved_for_commit": anchor_result["approved_for_commit"],
            "active_cycles": stats.active_count, "masked_cycles": stats.masked_count,
            "future_blocked": future_blocked,
            "mean_kwh_per_ton": round(stats.mean_kwh_per_ton, 6), "weights": list(receipt.weights),
            "correction": True,
            "replayed_shifts": [
                {"shift_id": e.shift_id, "status": "COMMITTED", "weights": list(e.weights)} for e in entries
            ],
            "retired_shifts": list(retired), "stale_shifts": list(stale),
        }

    def _drop_staged_buffers(self, shift_ids: Iterable[str]) -> None:
        for sid in shift_ids:
            self._staged_buffers.pop(sid, None)

    def publish_rule_version(
        self, expected_lock_rev: int, tariff_scale: float | None = None,
        hoist_efficiency_factor: float | None = None, baseline_kwh_offset: float | None = None,
        overload_ton_limit: float | None = None, wind_halt_mps: float | None = None,
        learning_rate: float | None = None, grad_clip_norm: float | None = None,
        coeff_decay: float | None = None, notes: str = "",
    ) -> tuple[TariffRuleVersion, int, tuple[str, ...]]:
        with self._op_lock:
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
        with self._op_lock:
            outcome = self.store.rollback_rule_version(target_version, expected_lock_rev, reason)
            self._staged_buffers, evicted = self.accum.isolate_stale_buffers(self._staged_buffers, self.store.get_active_rule())
            return outcome, evicted

    def retract_crane_shard(
        self, shift_id: str, crane_id: str, expected_lock_rev: int,
        idempotency_key: str, reason: str = "late_shard_retraction",
    ) -> dict[str, Any]:
        """Retract a crane shard and atomically recompute the affected chain.

        The retraction marker, the recomputed anchor shift, the replay of every
        later same-version shift, and the idempotency receipt land in a single
        WAL transaction, so the official ledger always reflects exactly one
        complete accounting pass.
        """
        with self._op_lock:
            request_digest = self.store.compute_payload_hash(
                {"op": "retract", "shift_id": shift_id, "crane_id": crane_id, "reason": reason}
            )
            prior = self.store.get_idempotency_receipt(idempotency_key)
            if prior is not None:
                if prior.payload_hash != request_digest:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' already bound to a different payload"
                    )
                return {
                    "shift_id": shift_id, "retracted_crane_id": crane_id, "lock_rev": prior.lock_rev,
                    "recomputed": True, "deduplicated": True, "receipt": self._receipt_dict(prior),
                    "weights": list(prior.weights), "replayed_shifts": [], "stale_shifts": [],
                }

            state = self.store.get_state()
            active_rule = state.active_rule
            existing = self.store.get_shift_checkpoint(shift_id, active_rule.rule_version)
            if existing is None:
                others = self.store.get_shift_checkpoints_by_id(shift_id)
                if others:
                    versions = sorted({c.rule_version for c in others})
                    raise VersionMismatchError(
                        f"Shift '{shift_id}' is committed under rule v{versions}; "
                        f"active rule is v{active_rule.rule_version}"
                    )
                raise WalStorageError(
                    f"Shift '{shift_id}' has no checkpoint under active rule v{active_rule.rule_version}"
                )

            chain = self.store.list_committed_chain(active_rule.rule_version)
            retracted_pairs = {(s, c) for s, c, v in state.retracted_shards if v == active_rule.rule_version}
            new_pairs = set(retracted_pairs) | {(shift_id, crane_id)}

            remaining: list[CraneCycleRecord] = []
            for cid, status, payloads in self.store.get_shift_shards(shift_id, active_rule.rule_version):
                if status != "ACTIVE" or (shift_id, cid) in new_pairs:
                    continue
                remaining.extend(CraneCycleRecord.from_dict(p) for p in payloads)

            anchor_base = self._anchor_base_weights(
                active_rule, chain, existing, existing.shift_seq, shift_id
            )
            anchor_combined: list[CraneCycleRecord] = []
            if remaining:
                horizon = ShiftHorizon(
                    max(r.shift_seq for r in remaining), max(r.cycle_ts_ms for r in remaining)
                )
                classified = self.ingestor.classify_and_fence(remaining, horizon, retracted_shards=new_pairs)
                anchor_combined = list(classified.accepted) + list(classified.masked_slots)
            drop_anchor = not anchor_combined

            entries, retired, stale, final_weights, anchor_result = self._replay_chain(
                active_rule=active_rule, anchor_shift_id=shift_id, anchor_shift_seq=existing.shift_seq,
                anchor_records=anchor_combined, anchor_base=anchor_base,
                width=self._default_micro_batch_width(),
                retracted_pairs=new_pairs, drop_anchor=drop_anchor,
            )
            receipt = self.store.apply_shift_correction(
                rule_version=active_rule.rule_version,
                expected_lock_rev=expected_lock_rev,
                idempotency_key=idempotency_key,
                request_digest=request_digest,
                receipt_shift_id=shift_id,
                final_weights=final_weights,
                retractions=((shift_id, crane_id, reason),),
                recomputed=tuple(entries),
                retired_shift_ids=tuple(retired),
                stale_shift_ids=tuple(stale),
            )
            self._drop_staged_buffers([shift_id] + [e.shift_id for e in entries] + retired + stale)
            return {
                "shift_id": shift_id, "retracted_crane_id": crane_id, "lock_rev": receipt.lock_rev,
                "recomputed": True, "shift_fully_retracted": drop_anchor,
                "gate_status": anchor_result["gate_status"] if anchor_result is not None else None,
                "receipt": self._receipt_dict(receipt), "weights": list(receipt.weights),
                "replayed_shifts": [
                    {"shift_id": e.shift_id, "status": "COMMITTED", "weights": list(e.weights)} for e in entries
                ],
                "retired_shifts": list(retired), "stale_shifts": list(stale),
            }

    @staticmethod
    def _receipt_dict(receipt: LedgerReceipt) -> dict[str, Any]:
        return {
            "idempotency_key": receipt.idempotency_key, "shift_id": receipt.shift_id,
            "rule_version": receipt.rule_version, "lock_rev": receipt.lock_rev,
            "deduplicated": receipt.deduplicated, "status": receipt.status,
        }

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Iterable

from gantry_shift_accum.berth_crane_intake.contracts import (
    SLOT_ACTIVE,
    SLOT_EMPTY_RETURN,
    SLOT_IDLE_BERTH,
    CraneCycleRecord,
    ShiftHorizon,
)
from gantry_shift_accum.berth_crane_intake.service import BerthCycleIngestor
from gantry_shift_accum.hoist_energy_merge.contracts import MergedEnergyStats
from gantry_shift_accum.hoist_energy_merge.service import HoistEnergyReducer
from gantry_shift_accum.idle_slot_zeroer.service import IdleSlotZeroer
from gantry_shift_accum.overload_berth_gate.service import OverloadBerthGate
from gantry_shift_accum.shift_grad_accum.contracts import StepUpdateResult
from gantry_shift_accum.shift_grad_accum.service import ShiftGradientAccumulator
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion
from gantry_shift_accum.terminal_wal_ckpt.service import TerminalWalStore

from .contracts import BenchProbeResult, FaultReplayReport, ParityCaseResult


class CraneAuditReplayer:
    """Executes cross-mode parity verification, fault replays, and O(N) resource probes."""

    def __init__(self) -> None:
        self._ingestor = BerthCycleIngestor()
        self._zeroer = IdleSlotZeroer()
        self._reducer = HoistEnergyReducer()
        self._accum = ShiftGradientAccumulator()
        self._gate = OverloadBerthGate()

    @staticmethod
    def default_rule(baseline_offset: float = 12.5) -> TariffRuleVersion:
        return TariffRuleVersion(
            rule_version=1, tariff_scale=1.0, hoist_efficiency_factor=0.92,
            baseline_kwh_offset=baseline_offset, overload_ton_limit=65.0,
            wind_halt_mps=20.0, learning_rate=0.04, grad_clip_norm=1.5, coeff_decay=0.005,
        )

    @staticmethod
    def generate_synthetic_shift(
        shift_id: str, shift_seq: int, count: int,
        cranes: tuple[str, ...] = ("GC-01", "GC-02", "GC-03"),
        seed: int = 42, include_idle: bool = True, include_future: bool = False,
    ) -> list[CraneCycleRecord]:
        rng = random.Random(seed)
        base_ts = 1_733_700_000_000 + shift_seq * 28_800_000
        records: list[CraneCycleRecord] = []
        for idx in range(count):
            crane_id = cranes[idx % len(cranes)]
            if include_idle and idx % 7 == 6:
                kind = SLOT_EMPTY_RETURN if idx % 2 == 0 else SLOT_IDLE_BERTH
                records.append(CraneCycleRecord(
                    f"{shift_id}-{crane_id}-{idx}", shift_id, shift_seq, crane_id, idx + 1,
                    base_ts + idx * 15000, 0.0, 14.0, 22.0, 6.2, 5.0, kind, True,
                ))
                continue
            tons = round(18.0 + rng.uniform(0.0, 26.0), 4)
            lift = round(12.0 + rng.uniform(0.0, 14.0), 4)
            travel = round(18.0 + rng.uniform(0.0, 24.0), 4)
            energy = round(12.5 + 0.85 * tons + 0.35 * lift + 0.12 * travel + rng.uniform(-0.8, 0.8), 4)
            records.append(CraneCycleRecord(
                f"{shift_id}-{crane_id}-{idx}", shift_id, shift_seq, crane_id, idx + 1,
                base_ts + idx * 15000, tons, lift, travel, energy,
                round(4.0 + rng.uniform(0.0, 6.0), 2), SLOT_ACTIVE, True,
            ))
        if include_future:
            records.append(CraneCycleRecord(
                f"{shift_id}-FUTURE-1", f"{shift_id}-NEXT", shift_seq + 1, cranes[0], 1,
                base_ts + 40_000_000, 55.0, 22.0, 30.0, 120.0, 6.0, SLOT_ACTIVE, True,
            ))
        return records

    def run_mode(
        self, records: Iterable[CraneCycleRecord], rule: TariffRuleVersion,
        base_weights: tuple[float, float, float], horizon: ShiftHorizon,
        mode: str, micro_batch_size: int = 3, seed: int = 19,
    ) -> tuple[MergedEnergyStats, StepUpdateResult]:
        raw = list(records)
        if mode == "shuffled":
            random.Random(seed).shuffle(raw)
        classified = self._ingestor.classify_and_fence(raw, horizon)
        combined = list(classified.accepted) + list(classified.masked_slots)
        if not combined:
            return (
                self._reducer.finalize_stats(self._reducer.empty_accumulator("empty", rule)),
                self._accum.apply_shift_step(self._accum.create_buffer("empty", rule, base_weights), rule),
            )

        shift_id = combined[0].shift_id
        if mode == "sharded":
            shards = self._ingestor.partition_by_crane_shard(combined)
            shard_accs, grad_bufs = [], []
            for crane_id, recs in shards.items():
                frame = self._zeroer.normalize_batch(recs, rule)
                shard_accs.append(self._reducer.accumulate_features(frame.features, rule, shard_id=crane_id))
                buf = self._accum.create_buffer(shift_id, rule, base_weights)
                grad_bufs.append(self._accum.accumulate_micro_batch(buf, frame.features, rule))
            stats = self._reducer.finalize_stats(self._reducer.merge_accumulators(shard_accs, rule))
            return stats, self._accum.apply_shift_step(self._accum.merge_buffers(grad_bufs, rule), rule, stats)

        width = 1 if mode == "single" else (len(combined) if mode in {"full", "shuffled"} else micro_batch_size)
        slices = self._ingestor.slice_micro_batches(combined, micro_batch_size=width)
        slice_accs = []
        grad_buf = self._accum.create_buffer(shift_id, rule, base_weights)
        for sl in slices:
            frame = self._zeroer.normalize_batch(sl.records, rule)
            slice_accs.append(self._reducer.accumulate_features(frame.features, rule, shard_id=f"s-{sl.slice_index}"))
            grad_buf = self._accum.accumulate_micro_batch(grad_buf, frame.features, rule)
        stats = self._reducer.finalize_stats(self._reducer.merge_accumulators(slice_accs, rule))
        return stats, self._accum.apply_shift_step(grad_buf, rule, stats)

    @staticmethod
    def _max_diff(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return max(abs(x - y) for x, y in zip(a, b))

    def verify_parity_suite(self, rule: TariffRuleVersion | None = None) -> FaultReplayReport:
        active_rule = rule or self.default_rule()
        base_w = (0.85, 0.14, 0.06)
        base_records = self.generate_synthetic_shift("2026-12-09-DAY", 1, 24, include_idle=True, include_future=False)
        horizon = ShiftHorizon(cutoff_shift_seq=1, cutoff_epoch_ms=2_000_000_000_000)

        cases: list[ParityCaseResult] = []
        ref_stats, ref_step = self.run_mode(base_records, active_rule, base_w, horizon, "full")
        mode_w_diff, mode_s_diff = 0.0, 0.0
        for mode in ("single", "micro", "shuffled", "sharded"):
            st, step = self.run_mode(base_records, active_rule, base_w, horizon, mode, micro_batch_size=5)
            mode_w_diff = max(mode_w_diff, self._max_diff(ref_step.updated_weights, step.updated_weights))
            mode_s_diff = max(
                mode_s_diff,
                abs(ref_stats.mean_kwh_per_ton - st.mean_kwh_per_ton),
                abs(ref_stats.ton_variance - st.ton_variance),
            )
        cases.append(ParityCaseResult(
            "mode_equivalence_5way", mode_w_diff <= 1e-12 and mode_s_diff <= 1e-12,
            mode_w_diff, mode_s_diff, "single/micro/full/shuffled/sharded parity",
        ))

        padded = list(base_records) + [
            self._ingestor.build_padded_slot("2026-12-09-DAY", 1, "GC-01", i, 1_733_700_000_000) for i in range(6)
        ]
        pad_st, pad_step = self.run_mode(padded, active_rule, base_w, horizon, "micro", micro_batch_size=4)
        pad_w_diff = self._max_diff(ref_step.updated_weights, pad_step.updated_weights)
        pad_s_diff = abs(ref_stats.ton_variance - pad_st.ton_variance)
        cases.append(ParityCaseResult(
            "padding_and_idle_zero_contribution",
            pad_w_diff == 0.0 and pad_s_diff == 0.0 and pad_st.active_count == ref_stats.active_count,
            pad_w_diff, pad_s_diff, "padding slots contributed exact zero",
        ))

        with_future = self.generate_synthetic_shift("2026-12-09-DAY", 1, 24, include_idle=True, include_future=True)
        fut_st, fut_step = self.run_mode(with_future, active_rule, base_w, horizon, "full")
        fut_w_diff = self._max_diff(ref_step.updated_weights, fut_step.updated_weights)
        fut_s_diff = abs(ref_stats.mean_kwh_per_ton - fut_st.mean_kwh_per_ton)
        cases.append(ParityCaseResult(
            "future_shift_horizon_isolation", fut_w_diff == 0.0 and fut_s_diff == 0.0,
            fut_w_diff, fut_s_diff, "future shift excluded from current horizon",
        ))

        offset_rule = self.default_rule(baseline_offset=0.0)
        offset_recs = [
            CraneCycleRecord("O1", "S-OFF", 1, "GC-01", 1, 1000, 1e12 + 1.0, 10.0, 20.0, 1e110, 3.0),
            CraneCycleRecord("O2", "S-OFF", 1, "GC-01", 2, 2000, 1e12 + 3.0, 10.0, 20.0, 1e110, 3.0),
        ]
        off_stats = self._reducer.reduce_features(self._zeroer.normalize_batch(offset_recs, offset_rule).features, offset_rule)
        off_ok = math.isfinite(off_stats.ton_variance) and abs(off_stats.ton_variance - 1.0) <= 1e-9 and math.isfinite(off_stats.energy_concentration_log)
        cases.append(ParityCaseResult(
            "large_offset_and_extreme_scale", off_ok, 0.0, abs(off_stats.ton_variance - 1.0), f"ton_var={off_stats.ton_variance:.6f}",
        ))

        const_recs = [
            CraneCycleRecord("C1", "S-CONST", 1, "GC-01", 1, 1000, 30.0, 15.0, 20.0, 40.0, 4.0),
            CraneCycleRecord("C2", "S-CONST", 1, "GC-01", 2, 2000, 30.0, 15.0, 20.0, 40.0, 4.0),
        ]
        c_frame = self._zeroer.normalize_batch(const_recs, active_rule)
        z_map = self._zeroer.standardize_active_tons(c_frame.features, c_frame.bucket_stats)
        zero_ok = c_frame.bucket_stats.variance_guarded and all(v == 0.0 for v in z_map.values())
        cases.append(ParityCaseResult("zero_variance_guard", zero_ok, 0.0, 0.0, "constant-load batch guarded cleanly"))

        store = TerminalWalStore(":memory:")
        try:
            r2, rev = store.publish_rule_version(1.1, 0.9, 10.0, 65.0, 20.0, 0.04, 1.5, 0.005, expected_lock_rev=0)
            st_v2 = self._reducer.reduce_features(self._zeroer.normalize_batch(base_records[:6], r2).features, r2)
            store.commit_shift_checkpoint(
                "2026-12-09-DAY", 1, r2.rule_version, r2.tariff_hash(), st_v2.active_count, st_v2.total_tonnage,
                st_v2.mean_kwh_per_ton, (0.84, 0.14, 0.06), {"GC-01": [r.to_dict() for r in base_records[:6]]},
                expected_lock_rev=rev, idempotency_key="replay-v2-check",
            )
            outcome = store.rollback_rule_version(1, expected_lock_rev=rev + 1, reason="audit_probe")
            rb_ok = outcome.isolated_checkpoints == 1 and store.get_active_rule().rule_version == 1
        finally:
            store.close()
        cases.append(ParityCaseResult("rollback_checkpoint_isolation", rb_ok, 0.0, 0.0, "superseded checkpoint isolated on rollback"))
        return FaultReplayReport(all_passed=all(c.passed for c in cases), cases=tuple(cases))

    def run_bench(self, items: int = 1000, micro_batch_size: int = 25) -> BenchProbeResult:
        if items <= 0:
            raise ValueError("items must be positive")
        rule = self.default_rule()
        records = self.generate_synthetic_shift("2026-12-09-BENCH", 1, items, include_idle=True)
        horizon = ShiftHorizon(cutoff_shift_seq=1, cutoff_epoch_ms=2_000_000_000_000)

        tracemalloc.start()
        t_start = time.perf_counter()
        classified = self._ingestor.classify_and_fence(records, horizon)
        slices = self._ingestor.slice_micro_batches(
            list(classified.accepted) + list(classified.masked_slots), micro_batch_size=micro_batch_size
        )
        grad_buf = self._accum.create_buffer("2026-12-09-BENCH", rule, (0.85, 0.14, 0.06))
        batch_durations: list[float] = []
        acc_list = []
        for sl in slices:
            b0 = time.perf_counter()
            frame = self._zeroer.normalize_batch(sl.records, rule)
            acc_list.append(self._reducer.accumulate_features(frame.features, rule, shard_id=f"b-{sl.slice_index}"))
            grad_buf = self._accum.accumulate_micro_batch(grad_buf, frame.features, rule)
            batch_durations.append((time.perf_counter() - b0) * 1000.0)
        stats = self._reducer.finalize_stats(self._reducer.merge_accumulators(acc_list, rule))
        step = self._accum.apply_shift_step(grad_buf, rule, stats)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(batch_durations) or [0.0]
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        return BenchProbeResult(
            items=items, batches=len(slices), elapsed_ms=elapsed_ms,
            items_per_sec=items / max(1e-6, elapsed_ms / 1000.0),
            p95_batch_ms=sorted_lat[p95_idx], peak_memory_kb=peak_bytes / 1024.0,
            weights_final=step.updated_weights,
        )

from __future__ import annotations

import math
from typing import Iterable

from gantry_shift_accum.hoist_energy_merge.contracts import MergedEnergyStats
from gantry_shift_accum.idle_slot_zeroer.contracts import NormalizedCycleFeature
from gantry_shift_accum.shift_grad_accum.contracts import ShiftGradBuffer, StepUpdateResult
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    TariffRuleVersion,
    VersionMismatchError,
)

from .contracts import (
    GATE_DAMPED,
    GATE_PASS,
    GATE_QUARANTINED,
    BerthGateDecision,
    CraneShardVerdict,
)


class OverloadBerthGate:
    """Enforces rule version fences, wind-halt quarantine, and overload shard damping."""

    @staticmethod
    def verify_version_fence(
        active_rule: TariffRuleVersion,
        merged_stats: MergedEnergyStats | None = None,
        grad_buf: ShiftGradBuffer | None = None,
        step_res: StepUpdateResult | None = None,
    ) -> None:
        """Reject any downstream artifact whose rule_version or tariff_hash is stale."""
        t_hash = active_rule.tariff_hash()
        if merged_stats is not None:
            if merged_stats.rule_version != active_rule.rule_version or merged_stats.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"MergedEnergyStats rule v{merged_stats.rule_version} violates active v{active_rule.rule_version}"
                )
        if grad_buf is not None:
            if grad_buf.rule_version != active_rule.rule_version or grad_buf.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"ShiftGradBuffer rule v{grad_buf.rule_version} violates active v{active_rule.rule_version}"
                )
        if step_res is not None:
            if step_res.rule_version != active_rule.rule_version or step_res.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"StepUpdateResult rule v{step_res.rule_version} violates active v{active_rule.rule_version}"
                )

    def evaluate_crane_shards(
        self,
        shift_id: str,
        features: Iterable[NormalizedCycleFeature],
        merged_stats: MergedEnergyStats,
        active_rule: TariffRuleVersion,
        damping_factor: float = 0.35,
        max_outlier_zscore: float = 4.5,
    ) -> BerthGateDecision:
        """Assess wind-halt and overload anomalies per crane while preserving heavy-bulk tail lifts."""
        self.verify_version_fence(active_rule, merged_stats=merged_stats)
        t_hash = active_rule.tariff_hash()
        by_crane: dict[str, list[NormalizedCycleFeature]] = {}
        for feat in features:
            if feat.rule_version != active_rule.rule_version or feat.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"Feature '{feat.record_id}' rule v{feat.rule_version} violates active v{active_rule.rule_version}"
                )
            if feat.is_active:
                by_crane.setdefault(feat.crane_id, []).append(feat)

        if not by_crane or merged_stats.empty_reduction:
            return BerthGateDecision(
                shift_id=shift_id,
                rule_version=active_rule.rule_version,
                tariff_hash=t_hash,
                overall_status=GATE_PASS,
                crane_verdicts=(),
                crane_scale_items=(),
                approved_for_commit=True,
                rollback_recommended=False,
                summary_reason="empty_or_masked_shift",
            )

        verdicts: list[CraneShardVerdict] = []
        scales: list[tuple[str, float]] = []
        any_damped = False
        any_quarantined = False
        active_cranes = 0

        for crane_id in sorted(by_crane.keys()):
            c_feats = by_crane[crane_id]
            n_cycles = len(c_feats)
            overload_cnt = sum(1 for f in c_feats if f.raw_tons > active_rule.overload_ton_limit)
            wind_cnt = sum(1 for f in c_feats if f.wind_mps >= active_rule.wind_halt_mps)
            max_tons = max(f.raw_tons for f in c_feats)
            max_wind = max(f.wind_mps for f in c_feats)
            crane_mean_tons = sum(f.raw_tons for f in c_feats) / n_cycles

            if merged_stats.ton_std > 1e-12:
                zscore = abs(crane_mean_tons - merged_stats.mean_ton_norm * 25.0) / merged_stats.ton_std
            else:
                zscore = 0.0

            if wind_cnt * 2 > n_cycles:
                status = GATE_QUARANTINED
                scale = 0.0
                reason = f"wind_halt_exceeded:{wind_cnt}/{n_cycles}"
                any_quarantined = True
            elif (
                max_tons > active_rule.overload_ton_limit * 1.25
                or overload_cnt * 2 > n_cycles
                or zscore > max_outlier_zscore
            ):
                status = GATE_DAMPED
                scale = max(0.05, min(1.0, float(damping_factor)))
                reason = f"overload_or_skew_damped:over={overload_cnt},z={zscore:.2f}"
                any_damped = True
                active_cranes += 1
            else:
                status = GATE_PASS
                scale = 1.0
                reason = "nominal_heavy_bulk_retained" if overload_cnt > 0 else "nominal"
                active_cranes += 1

            verdicts.append(
                CraneShardVerdict(
                    crane_id=crane_id,
                    status=status,
                    damping_scale=scale,
                    active_cycles=n_cycles,
                    overload_cycles=overload_cnt,
                    wind_halt_cycles=wind_cnt,
                    max_ton_observed=max_tons,
                    max_wind_observed=max_wind,
                    zscore_deviation=zscore,
                    reason=reason,
                )
            )
            scales.append((crane_id, scale))

        if any_quarantined and active_cranes == 0:
            overall = GATE_QUARANTINED
            approved = False
            summary = "all_crane_shards_quarantined_by_wind_halt"
        elif any_quarantined or any_damped:
            overall = GATE_DAMPED
            approved = True
            summary = "partial_crane_damping_or_wind_quarantine_applied"
        else:
            overall = GATE_PASS
            approved = True
            summary = "all_crane_shards_nominal"

        return BerthGateDecision(
            shift_id=shift_id,
            rule_version=active_rule.rule_version,
            tariff_hash=t_hash,
            overall_status=overall,
            crane_verdicts=tuple(verdicts),
            crane_scale_items=tuple(scales),
            approved_for_commit=approved,
            rollback_recommended=False,
            summary_reason=summary,
        )

    def validate_step_safety(
        self,
        decision: BerthGateDecision,
        step_res: StepUpdateResult,
        active_rule: TariffRuleVersion,
    ) -> BerthGateDecision:
        """Verify version alignment and parameter stability prior to WAL persistence."""
        self.verify_version_fence(active_rule, step_res=step_res)
        if decision.rule_version != active_rule.rule_version or decision.tariff_hash != active_rule.tariff_hash():
            raise VersionMismatchError("Gate decision rule version mismatches active rule")

        weights = step_res.updated_weights
        finite_ok = all(math.isfinite(w) for w in weights)
        bounds_ok = all(-10.0 <= w <= 50.0 for w in weights)
        if not finite_ok or not bounds_ok:
            return BerthGateDecision(
                shift_id=decision.shift_id,
                rule_version=decision.rule_version,
                tariff_hash=decision.tariff_hash,
                overall_status=GATE_QUARANTINED,
                crane_verdicts=decision.crane_verdicts,
                crane_scale_items=decision.crane_scale_items,
                approved_for_commit=False,
                rollback_recommended=True,
                summary_reason="weight_stability_bound_breached",
            )
        return decision

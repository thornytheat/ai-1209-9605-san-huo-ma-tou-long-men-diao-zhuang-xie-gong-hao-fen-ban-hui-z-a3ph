from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable

from gantry_shift_accum.berth_crane_intake.contracts import (
    MISSING_SENTINELS,
    SLOT_ACTIVE,
    VALID_SLOT_KINDS,
    CraneCycleRecord,
)
from gantry_shift_accum.terminal_wal_ckpt.contracts import TariffRuleVersion

from .contracts import BucketScaleStats, NormalizedCycleFeature, ZeroedBatchFrame

_PREC = 60


class IdleSlotZeroer:
    """Normalizes active crane cycles and masks idle, padded, or invalid slots to zero."""

    @staticmethod
    def inspect_mask_reason(rec: CraneCycleRecord) -> str:
        if not rec.is_valid:
            return "invalid_telemetry"
        if rec.slot_kind not in VALID_SLOT_KINDS:
            return "unknown_slot_kind"
        if rec.slot_kind != SLOT_ACTIVE:
            return f"masked_slot:{rec.slot_kind}"
        numeric_fields = (
            rec.grab_tons,
            rec.hoist_height_m,
            rec.trolley_span_m,
            rec.energy_kwh,
            rec.wind_mps,
        )
        if any(not math.isfinite(val) for val in numeric_fields):
            return "non_finite_value"
        if any(
            val in MISSING_SENTINELS
            for val in (rec.grab_tons, rec.hoist_height_m, rec.trolley_span_m, rec.energy_kwh)
        ):
            return "missing_sentinel"
        if rec.grab_tons <= 0.0:
            return "non_positive_grab_tons"
        if rec.hoist_height_m < 0.0 or rec.trolley_span_m < 0.0 or rec.energy_kwh < 0.0:
            return "negative_physical_metric"
        return ""

    def normalize_record(
        self,
        rec: CraneCycleRecord,
        rule: TariffRuleVersion,
    ) -> NormalizedCycleFeature:
        """Transform a single crane cycle under the active tariff rule version."""
        reason = self.inspect_mask_reason(rec)
        t_hash = rule.tariff_hash()
        if reason:
            return NormalizedCycleFeature(
                record_id=rec.record_id,
                shift_id=rec.shift_id,
                shift_seq=rec.shift_seq,
                crane_id=rec.crane_id,
                cycle_seq=rec.cycle_seq,
                rule_version=rule.rule_version,
                tariff_hash=t_hash,
                is_active=False,
                mask_reason=reason,
                effective_weight=0.0,
                ton_norm=0.0,
                lift_norm=0.0,
                travel_norm=0.0,
                net_energy_kwh=0.0,
                raw_tons=0.0,
                raw_energy_kwh=0.0,
                wind_mps=0.0,
            )

        with localcontext() as ctx:
            ctx.prec = _PREC
            tons_d = Decimal.from_float(rec.grab_tons)
            lift_d = Decimal.from_float(rec.hoist_height_m)
            travel_d = Decimal.from_float(rec.trolley_span_m)
            energy_d = Decimal.from_float(rec.energy_kwh)
            offset_d = Decimal.from_float(rule.baseline_kwh_offset)
            scale_d = Decimal.from_float(rule.tariff_scale)
            eff_d = Decimal.from_float(rule.hoist_efficiency_factor)

            ton_norm = float(tons_d / Decimal(25))
            lift_norm = float((lift_d / Decimal(20)) / eff_d)
            travel_norm = float(travel_d / Decimal(40))
            net_d = (energy_d - offset_d) * scale_d
            net_energy = float(net_d)

        return NormalizedCycleFeature(
            record_id=rec.record_id,
            shift_id=rec.shift_id,
            shift_seq=rec.shift_seq,
            crane_id=rec.crane_id,
            cycle_seq=rec.cycle_seq,
            rule_version=rule.rule_version,
            tariff_hash=t_hash,
            is_active=True,
            mask_reason="",
            effective_weight=float(rec.grab_tons),
            ton_norm=ton_norm,
            lift_norm=lift_norm,
            travel_norm=travel_norm,
            net_energy_kwh=net_energy,
            raw_tons=float(rec.grab_tons),
            raw_energy_kwh=float(rec.energy_kwh),
            wind_mps=float(rec.wind_mps),
        )

    def compute_bucket_stats(
        self,
        features: Iterable[NormalizedCycleFeature],
        rule: TariffRuleVersion,
    ) -> BucketScaleStats:
        """Compute guarded mean and dispersion over active features only."""
        all_items = list(features)
        active = sorted((f for f in all_items if f.is_active), key=lambda f: f.canonical_key())
        masked_count = len(all_items) - len(active)
        if not active:
            return BucketScaleStats(
                active_count=0,
                masked_count=masked_count,
                mean_tons=0.0,
                std_tons=0.0,
                mean_energy_per_ton=0.0,
                variance_guarded=True,
                empty_bucket=True,
                rule_version=rule.rule_version,
            )

        with localcontext() as ctx:
            ctx.prec = _PREC
            anchor = Decimal.from_float(active[0].raw_tons)
            delta_sum = Decimal(0)
            ratio_sum = Decimal(0)
            n = Decimal(len(active))
            for feat in active:
                t_d = Decimal.from_float(feat.raw_tons)
                e_d = Decimal.from_float(feat.net_energy_kwh)
                delta_sum += t_d - anchor
                ratio_sum += e_d / t_d
            mean_delta = delta_sum / n
            mean_tons_d = anchor + mean_delta

            sq_sum = Decimal(0)
            for feat in active:
                diff = Decimal.from_float(feat.raw_tons) - mean_tons_d
                sq_sum += diff * diff
            var_d = sq_sum / n
            std_d = var_d.sqrt() if var_d > 0 else Decimal(0)

            mean_tons = float(mean_tons_d)
            std_tons = float(std_d)
            mean_ept = float(ratio_sum / n)

        variance_guarded = len(active) < 2 or std_tons <= 1e-18
        if variance_guarded:
            std_tons = 0.0

        return BucketScaleStats(
            active_count=len(active),
            masked_count=masked_count,
            mean_tons=mean_tons,
            std_tons=std_tons,
            mean_energy_per_ton=mean_ept,
            variance_guarded=variance_guarded,
            empty_bucket=False,
            rule_version=rule.rule_version,
        )

    def normalize_batch(
        self,
        records: Iterable[CraneCycleRecord],
        rule: TariffRuleVersion,
    ) -> ZeroedBatchFrame:
        """Normalize a batch and produce guarded bucket statistics."""
        ordered = sorted(records, key=lambda r: r.canonical_key())
        features = tuple(self.normalize_record(rec, rule) for rec in ordered)
        stats = self.compute_bucket_stats(features, rule)
        return ZeroedBatchFrame(
            features=features,
            bucket_stats=stats,
            rule_version=rule.rule_version,
            tariff_hash=rule.tariff_hash(),
        )

    @staticmethod
    def standardize_active_tons(
        features: Iterable[NormalizedCycleFeature],
        stats: BucketScaleStats,
    ) -> dict[str, float]:
        """Return z-standardized tonnage per record_id with zero-variance protection."""
        result: dict[str, float] = {}
        for feat in features:
            if not feat.is_active or stats.empty_bucket or stats.variance_guarded or stats.std_tons <= 0.0:
                result[feat.record_id] = 0.0
            else:
                with localcontext() as ctx:
                    ctx.prec = _PREC
                    z = (Decimal.from_float(feat.raw_tons) - Decimal.from_float(stats.mean_tons)) / Decimal.from_float(stats.std_tons)
                    result[feat.record_id] = float(z)
        return result

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, localcontext
from typing import Iterable

from gantry_shift_accum.idle_slot_zeroer.contracts import NormalizedCycleFeature
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    TariffRuleVersion,
    VersionMismatchError,
)

from .contracts import MergedEnergyStats, ShardAccumulator

_PREC = 60


def _safe_neg_exp(delta: float) -> float:
    if delta >= 0.0:
        return 1.0
    if delta < -700.0:
        return 0.0
    return math.exp(delta)


class HoistEnergyReducer:
    """Deterministic cross-crane feature reducer invariant to batching and shard splits."""

    @staticmethod
    def _digest_fields(
        rule_version: int,
        tariff_hash: str,
        active_count: int,
        sum_weight: str,
        sum_weighted_energy: str,
        crane_ids: tuple[str, ...],
    ) -> str:
        raw = f"{rule_version}:{tariff_hash}:{active_count}:{sum_weight}:{sum_weighted_energy}:{','.join(crane_ids)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def empty_accumulator(self, shard_id: str, rule: TariffRuleVersion) -> ShardAccumulator:
        t_hash = rule.tariff_hash()
        return ShardAccumulator(
            shard_id=shard_id,
            rule_version=rule.rule_version,
            tariff_hash=t_hash,
            active_count=0,
            masked_count=0,
            sum_weight="0",
            sum_weighted_ton_norm="0",
            sum_weighted_lift_norm="0",
            sum_weighted_travel_norm="0",
            sum_weighted_energy="0",
            ton_anchor="0",
            sum_ton_delta="0",
            sum_ton_delta_sq="0",
            max_scaled_energy=0.0,
            sum_exp_scaled_energy=0.0,
            crane_ids=(),
            canonical_digest=self._digest_fields(rule.rule_version, t_hash, 0, "0", "0", ()),
        )

    def accumulate_features(
        self,
        features: Iterable[NormalizedCycleFeature],
        rule: TariffRuleVersion,
        shard_id: str = "default",
    ) -> ShardAccumulator:
        """Accumulate normalized features into an order-invariant shard state."""
        t_hash = rule.tariff_hash()
        all_items = list(features)
        for feat in all_items:
            if feat.rule_version != rule.rule_version or feat.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"Feature rule version {feat.rule_version} does not match active version {rule.rule_version}"
                )

        active = sorted((f for f in all_items if f.is_active), key=lambda f: f.canonical_key())
        masked_count = len(all_items) - len(active)
        if not active:
            base = self.empty_accumulator(shard_id, rule)
            return ShardAccumulator(
                shard_id=base.shard_id,
                rule_version=base.rule_version,
                tariff_hash=base.tariff_hash,
                active_count=0,
                masked_count=masked_count,
                sum_weight=base.sum_weight,
                sum_weighted_ton_norm=base.sum_weighted_ton_norm,
                sum_weighted_lift_norm=base.sum_weighted_lift_norm,
                sum_weighted_travel_norm=base.sum_weighted_travel_norm,
                sum_weighted_energy=base.sum_weighted_energy,
                ton_anchor=base.ton_anchor,
                sum_ton_delta=base.sum_ton_delta,
                sum_ton_delta_sq=base.sum_ton_delta_sq,
                max_scaled_energy=0.0,
                sum_exp_scaled_energy=0.0,
                crane_ids=(),
                canonical_digest=base.canonical_digest,
            )

        scale_denom = max(1.0, float(rule.overload_ton_limit))
        scaled_vals = [float(f.net_energy_kwh) / scale_denom for f in active]
        max_u = max(scaled_vals)
        sum_exp = sum(_safe_neg_exp(u - max_u) for u in scaled_vals)

        with localcontext() as ctx:
            ctx.prec = _PREC
            anchor = min(Decimal.from_float(f.raw_tons) for f in active)
            sum_w = Decimal(0)
            sum_w_ton = Decimal(0)
            sum_w_lift = Decimal(0)
            sum_w_travel = Decimal(0)
            sum_w_energy = Decimal(0)
            sum_delta = Decimal(0)
            sum_delta_sq = Decimal(0)

            for feat in active:
                w_d = Decimal.from_float(feat.effective_weight)
                t_norm = Decimal.from_float(feat.ton_norm)
                l_norm = Decimal.from_float(feat.lift_norm)
                tr_norm = Decimal.from_float(feat.travel_norm)
                e_d = Decimal.from_float(feat.net_energy_kwh)
                raw_t = Decimal.from_float(feat.raw_tons)

                sum_w += w_d
                sum_w_ton += w_d * t_norm
                sum_w_lift += w_d * l_norm
                sum_w_travel += w_d * tr_norm
                sum_w_energy += w_d * e_d

                delta = raw_t - anchor
                sum_delta += delta
                sum_delta_sq += delta * delta

            crane_ids = tuple(sorted({f.crane_id for f in active}))
            s_w = str(+sum_w)
            s_e = str(+sum_w_energy)
            digest = self._digest_fields(
                rule.rule_version, t_hash, len(active), s_w, s_e, crane_ids
            )
            return ShardAccumulator(
                shard_id=shard_id,
                rule_version=rule.rule_version,
                tariff_hash=t_hash,
                active_count=len(active),
                masked_count=masked_count,
                sum_weight=s_w,
                sum_weighted_ton_norm=str(+sum_w_ton),
                sum_weighted_lift_norm=str(+sum_w_lift),
                sum_weighted_travel_norm=str(+sum_w_travel),
                sum_weighted_energy=s_e,
                ton_anchor=str(+anchor),
                sum_ton_delta=str(+sum_delta),
                sum_ton_delta_sq=str(+sum_delta_sq),
                max_scaled_energy=max_u,
                sum_exp_scaled_energy=sum_exp,
                crane_ids=crane_ids,
                canonical_digest=digest,
            )

    def merge_accumulators(
        self,
        accumulators: Iterable[ShardAccumulator],
        rule: TariffRuleVersion,
        merged_id: str = "merged",
    ) -> ShardAccumulator:
        """Associatively and commutatively combine shard accumulators."""
        t_hash = rule.tariff_hash()
        items = list(accumulators)
        for acc in items:
            if acc.rule_version != rule.rule_version or acc.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"Shard '{acc.shard_id}' version {acc.rule_version} mismatches active {rule.rule_version}"
                )

        total_masked = sum(a.masked_count for a in items)
        non_empty = [a for a in items if a.active_count > 0]
        if not non_empty:
            base = self.empty_accumulator(merged_id, rule)
            return ShardAccumulator(
                shard_id=base.shard_id,
                rule_version=base.rule_version,
                tariff_hash=base.tariff_hash,
                active_count=0,
                masked_count=total_masked,
                sum_weight=base.sum_weight,
                sum_weighted_ton_norm=base.sum_weighted_ton_norm,
                sum_weighted_lift_norm=base.sum_weighted_lift_norm,
                sum_weighted_travel_norm=base.sum_weighted_travel_norm,
                sum_weighted_energy=base.sum_weighted_energy,
                ton_anchor=base.ton_anchor,
                sum_ton_delta=base.sum_ton_delta,
                sum_ton_delta_sq=base.sum_ton_delta_sq,
                max_scaled_energy=0.0,
                sum_exp_scaled_energy=0.0,
                crane_ids=(),
                canonical_digest=base.canonical_digest,
            )

        max_u = max(a.max_scaled_energy for a in non_empty)
        sum_exp = sum(
            a.sum_exp_scaled_energy * _safe_neg_exp(a.max_scaled_energy - max_u)
            for a in non_empty
        )

        with localcontext() as ctx:
            ctx.prec = _PREC
            new_anchor = min(Decimal(a.ton_anchor) for a in non_empty)
            total_active = 0
            sum_w = Decimal(0)
            sum_w_ton = Decimal(0)
            sum_w_lift = Decimal(0)
            sum_w_travel = Decimal(0)
            sum_w_energy = Decimal(0)
            sum_delta = Decimal(0)
            sum_delta_sq = Decimal(0)
            crane_set: set[str] = set()

            for acc in non_empty:
                n_a = Decimal(acc.active_count)
                total_active += acc.active_count
                sum_w += Decimal(acc.sum_weight)
                sum_w_ton += Decimal(acc.sum_weighted_ton_norm)
                sum_w_lift += Decimal(acc.sum_weighted_lift_norm)
                sum_w_travel += Decimal(acc.sum_weighted_travel_norm)
                sum_w_energy += Decimal(acc.sum_weighted_energy)

                shift = Decimal(acc.ton_anchor) - new_anchor
                d_a = Decimal(acc.sum_ton_delta)
                sq_a = Decimal(acc.sum_ton_delta_sq)
                sum_delta += d_a + n_a * shift
                sum_delta_sq += sq_a + Decimal(2) * shift * d_a + n_a * shift * shift
                crane_set.update(acc.crane_ids)

            cranes = tuple(sorted(crane_set))
            s_w = str(+sum_w)
            s_e = str(+sum_w_energy)
            digest = self._digest_fields(rule.rule_version, t_hash, total_active, s_w, s_e, cranes)
            return ShardAccumulator(
                shard_id=merged_id,
                rule_version=rule.rule_version,
                tariff_hash=t_hash,
                active_count=total_active,
                masked_count=total_masked,
                sum_weight=s_w,
                sum_weighted_ton_norm=str(+sum_w_ton),
                sum_weighted_lift_norm=str(+sum_w_lift),
                sum_weighted_travel_norm=str(+sum_w_travel),
                sum_weighted_energy=s_e,
                ton_anchor=str(+new_anchor),
                sum_ton_delta=str(+sum_delta),
                sum_ton_delta_sq=str(+sum_delta_sq),
                max_scaled_energy=max_u,
                sum_exp_scaled_energy=sum_exp,
                crane_ids=cranes,
                canonical_digest=digest,
            )

    @staticmethod
    def finalize_stats(acc: ShardAccumulator) -> MergedEnergyStats:
        """Convert a merged shard accumulator into finite finalized energy statistics."""
        if acc.active_count == 0 or Decimal(acc.sum_weight) <= 0:
            return MergedEnergyStats(
                rule_version=acc.rule_version,
                tariff_hash=acc.tariff_hash,
                active_count=0,
                masked_count=acc.masked_count,
                total_tonnage=0.0,
                mean_ton_norm=0.0,
                mean_lift_norm=0.0,
                mean_travel_norm=0.0,
                mean_kwh_per_ton=0.0,
                ton_variance=0.0,
                ton_std=0.0,
                energy_concentration_log=0.0,
                crane_ids=(),
                empty_reduction=True,
            )

        with localcontext() as ctx:
            ctx.prec = _PREC
            w_d = Decimal(acc.sum_weight)
            n_d = Decimal(acc.active_count)
            mean_ton_norm = float(Decimal(acc.sum_weighted_ton_norm) / w_d)
            mean_lift_norm = float(Decimal(acc.sum_weighted_lift_norm) / w_d)
            mean_travel_norm = float(Decimal(acc.sum_weighted_travel_norm) / w_d)
            mean_kwh_per_ton = float(Decimal(acc.sum_weighted_energy) / w_d)

            d_sum = Decimal(acc.sum_ton_delta)
            sq_sum = Decimal(acc.sum_ton_delta_sq)
            mean_delta = d_sum / n_d
            var_d = (sq_sum / n_d) - (mean_delta * mean_delta)
            if var_d < 0:
                var_d = Decimal(0)
            std_d = var_d.sqrt() if var_d > 0 else Decimal(0)
            total_tons = float(w_d)
            ton_var = float(var_d)
            ton_std = float(std_d)

        conc_log = acc.max_scaled_energy + math.log(max(1e-300, acc.sum_exp_scaled_energy))
        return MergedEnergyStats(
            rule_version=acc.rule_version,
            tariff_hash=acc.tariff_hash,
            active_count=acc.active_count,
            masked_count=acc.masked_count,
            total_tonnage=total_tons,
            mean_ton_norm=mean_ton_norm,
            mean_lift_norm=mean_lift_norm,
            mean_travel_norm=mean_travel_norm,
            mean_kwh_per_ton=mean_kwh_per_ton,
            ton_variance=ton_var,
            ton_std=ton_std,
            energy_concentration_log=conc_log,
            crane_ids=acc.crane_ids,
            empty_reduction=False,
        )

    def reduce_features(
        self,
        features: Iterable[NormalizedCycleFeature],
        rule: TariffRuleVersion,
    ) -> MergedEnergyStats:
        acc = self.accumulate_features(features, rule, shard_id="full")
        return self.finalize_stats(acc)

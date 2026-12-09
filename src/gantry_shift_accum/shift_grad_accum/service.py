from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable

from gantry_shift_accum.hoist_energy_merge.contracts import MergedEnergyStats
from gantry_shift_accum.idle_slot_zeroer.contracts import NormalizedCycleFeature
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    TariffRuleVersion,
    VersionMismatchError,
)

from .contracts import ShiftGradBuffer, StepUpdateResult

_PREC = 60


class ShiftGradientAccumulator:
    """Computes shift-level regression gradients with deterministic micro-batch accumulation."""

    @staticmethod
    def create_buffer(
        shift_id: str,
        rule: TariffRuleVersion,
        base_weights: tuple[float, float, float],
    ) -> ShiftGradBuffer:
        return ShiftGradBuffer(
            shift_id=shift_id,
            rule_version=rule.rule_version,
            tariff_hash=rule.tariff_hash(),
            base_weights=(float(base_weights[0]), float(base_weights[1]), float(base_weights[2])),
            active_count=0,
            masked_count=0,
            sum_weight="0",
            sum_grad_ton="0",
            sum_grad_lift="0",
            sum_grad_travel="0",
            sum_weighted_loss="0",
            crane_ids=(),
        )

    @staticmethod
    def _validate_buffer(buf: ShiftGradBuffer, rule: TariffRuleVersion) -> None:
        if buf.rule_version != rule.rule_version or buf.tariff_hash != rule.tariff_hash():
            raise VersionMismatchError(
                f"Gradient buffer for shift '{buf.shift_id}' carries rule v{buf.rule_version}, "
                f"expected active v{rule.rule_version}"
            )

    def accumulate_micro_batch(
        self,
        buf: ShiftGradBuffer,
        features: Iterable[NormalizedCycleFeature],
        rule: TariffRuleVersion,
        crane_scales: dict[str, float] | None = None,
    ) -> ShiftGradBuffer:
        """Accumulate gradients from a micro-batch against frozen shift-start weights."""
        self._validate_buffer(buf, rule)
        t_hash = rule.tariff_hash()
        scales = crane_scales or {}

        items = sorted(features, key=lambda f: f.canonical_key())
        for feat in items:
            if feat.rule_version != rule.rule_version or feat.tariff_hash != t_hash:
                raise VersionMismatchError(
                    f"Feature '{feat.record_id}' rule v{feat.rule_version} mismatches v{rule.rule_version}"
                )

        with localcontext() as ctx:
            ctx.prec = _PREC
            w0 = Decimal.from_float(buf.base_weights[0])
            w1 = Decimal.from_float(buf.base_weights[1])
            w2 = Decimal.from_float(buf.base_weights[2])
            sum_w = Decimal(buf.sum_weight)
            g0 = Decimal(buf.sum_grad_ton)
            g1 = Decimal(buf.sum_grad_lift)
            g2 = Decimal(buf.sum_grad_travel)
            loss_sum = Decimal(buf.sum_weighted_loss)

            active_added = 0
            masked_added = 0
            crane_set = set(buf.crane_ids)

            for feat in items:
                if not feat.is_active:
                    masked_added += 1
                    continue
                damping = Decimal.from_float(float(scales.get(feat.crane_id, 1.0)))
                if damping <= 0:
                    masked_added += 1
                    continue

                x0 = Decimal.from_float(feat.ton_norm)
                x1 = Decimal.from_float(feat.lift_norm)
                x2 = Decimal.from_float(feat.travel_norm)
                y = Decimal.from_float(feat.net_energy_kwh) / Decimal(25)
                wt = Decimal.from_float(feat.effective_weight) * damping

                pred = w0 * x0 + w1 * x1 + w2 * x2
                err = pred - y
                loss_i = Decimal("0.5") * err * err

                sum_w += wt
                g0 += wt * err * x0
                g1 += wt * err * x1
                g2 += wt * err * x2
                loss_sum += wt * loss_i
                active_added += 1
                crane_set.add(feat.crane_id)

            return ShiftGradBuffer(
                shift_id=buf.shift_id,
                rule_version=buf.rule_version,
                tariff_hash=buf.tariff_hash,
                base_weights=buf.base_weights,
                active_count=buf.active_count + active_added,
                masked_count=buf.masked_count + masked_added,
                sum_weight=str(+sum_w),
                sum_grad_ton=str(+g0),
                sum_grad_lift=str(+g1),
                sum_grad_travel=str(+g2),
                sum_weighted_loss=str(+loss_sum),
                crane_ids=tuple(sorted(crane_set)),
            )

    def merge_buffers(
        self,
        buffers: Iterable[ShiftGradBuffer],
        rule: TariffRuleVersion,
    ) -> ShiftGradBuffer:
        """Merge shard or micro-batch gradient buffers in an order-invariant manner."""
        items = list(buffers)
        if not items:
            raise ValueError("Cannot merge empty buffer list")
        for buf in items:
            self._validate_buffer(buf, rule)
            if buf.base_weights != items[0].base_weights:
                raise ValueError("Cannot merge gradient buffers with mismatched base_weights")

        with localcontext() as ctx:
            ctx.prec = _PREC
            sum_w = sum((Decimal(b.sum_weight) for b in items), Decimal(0))
            g0 = sum((Decimal(b.sum_grad_ton) for b in items), Decimal(0))
            g1 = sum((Decimal(b.sum_grad_lift) for b in items), Decimal(0))
            g2 = sum((Decimal(b.sum_grad_travel) for b in items), Decimal(0))
            loss_sum = sum((Decimal(b.sum_weighted_loss) for b in items), Decimal(0))

        cranes = tuple(sorted({c for b in items for c in b.crane_ids}))
        return ShiftGradBuffer(
            shift_id=items[0].shift_id,
            rule_version=rule.rule_version,
            tariff_hash=rule.tariff_hash(),
            base_weights=items[0].base_weights,
            active_count=sum(b.active_count for b in items),
            masked_count=sum(b.masked_count for b in items),
            sum_weight=str(+sum_w),
            sum_grad_ton=str(+g0),
            sum_grad_lift=str(+g1),
            sum_grad_travel=str(+g2),
            sum_weighted_loss=str(+loss_sum),
            crane_ids=cranes,
        )

    def apply_shift_step(
        self,
        buf: ShiftGradBuffer,
        rule: TariffRuleVersion,
        merged_stats: MergedEnergyStats | None = None,
    ) -> StepUpdateResult:
        """Apply clipped gradient descent and decay to yield updated shift coefficients."""
        self._validate_buffer(buf, rule)
        if merged_stats is not None:
            if merged_stats.rule_version != rule.rule_version or merged_stats.tariff_hash != rule.tariff_hash():
                raise VersionMismatchError("MergedEnergyStats rule version mismatches active rule")

        if buf.active_count == 0 or Decimal(buf.sum_weight) <= 0:
            return StepUpdateResult(
                shift_id=buf.shift_id,
                rule_version=buf.rule_version,
                tariff_hash=buf.tariff_hash,
                prev_weights=buf.base_weights,
                raw_gradient=(0.0, 0.0, 0.0),
                clipped_gradient=(0.0, 0.0, 0.0),
                updated_weights=buf.base_weights,
                mean_loss=0.0,
                was_clipped=False,
                empty_step=True,
            )

        with localcontext() as ctx:
            ctx.prec = _PREC
            w_d = Decimal(buf.sum_weight)
            rg0 = float(Decimal(buf.sum_grad_ton) / w_d)
            rg1 = float(Decimal(buf.sum_grad_lift) / w_d)
            rg2 = float(Decimal(buf.sum_grad_travel) / w_d)
            mean_loss = float(Decimal(buf.sum_weighted_loss) / w_d)

        raw_grad = (rg0, rg1, rg2)
        gnorm = math.sqrt(rg0 * rg0 + rg1 * rg1 + rg2 * rg2)
        clip = float(rule.grad_clip_norm)
        was_clipped = clip > 0.0 and gnorm > clip
        if was_clipped:
            scale = clip / gnorm
            cg = (rg0 * scale, rg1 * scale, rg2 * scale)
        else:
            cg = raw_grad

        decay = float(rule.coeff_decay)
        lr = float(rule.learning_rate)
        pw = buf.base_weights
        updated = (
            pw[0] * (1.0 - decay) - lr * cg[0],
            pw[1] * (1.0 - decay) - lr * cg[1],
            pw[2] * (1.0 - decay) - lr * cg[2],
        )
        if not all(math.isfinite(val) for val in updated):
            raise ValueError("Non-finite weights produced during shift update")

        return StepUpdateResult(
            shift_id=buf.shift_id,
            rule_version=buf.rule_version,
            tariff_hash=buf.tariff_hash,
            prev_weights=pw,
            raw_gradient=raw_grad,
            clipped_gradient=cg,
            updated_weights=updated,
            mean_loss=mean_loss,
            was_clipped=was_clipped,
            empty_step=False,
        )

    @staticmethod
    def isolate_stale_buffers(
        staged_buffers: dict[str, ShiftGradBuffer],
        active_rule: TariffRuleVersion,
    ) -> tuple[dict[str, ShiftGradBuffer], tuple[str, ...]]:
        """Purge staged gradient buffers that belong to superseded rule versions."""
        t_hash = active_rule.tariff_hash()
        retained: dict[str, ShiftGradBuffer] = {}
        evicted: list[str] = []
        for key, buf in sorted(staged_buffers.items()):
            if buf.rule_version == active_rule.rule_version and buf.tariff_hash == t_hash:
                retained[key] = buf
            else:
                evicted.append(key)
        return retained, tuple(evicted)

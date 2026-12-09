from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityCaseResult:
    """Outcome of a single deterministic alignment or fault-replay assertion."""

    case_name: str
    passed: bool
    max_weight_diff: float
    max_stat_diff: float
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated audit report across parity, masking, scale, and rollback probes."""

    all_passed: bool
    cases: tuple[ParityCaseResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "passed_count": sum(1 for c in self.cases if c.passed),
            "total_cases": len(self.cases),
            "cases": [
                {
                    "case_name": c.case_name,
                    "passed": c.passed,
                    "max_weight_diff": c.max_weight_diff,
                    "max_stat_diff": c.max_stat_diff,
                    "detail": c.detail,
                }
                for c in self.cases
            ],
        }


@dataclass(frozen=True)
class BenchProbeResult:
    """Throughput, tail-latency, and peak memory footprint telemetry."""

    items: int
    batches: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    weights_final: tuple[float, float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "weights_final": [round(w, 8) for w in self.weights_final],
        }

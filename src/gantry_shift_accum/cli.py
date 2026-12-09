from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from gantry_shift_accum.berth_crane_intake.contracts import ShiftHorizon
from gantry_shift_accum.coordinator import GantryShiftCoordinator
from gantry_shift_accum.crane_audit_replay.service import CraneAuditReplayer
from gantry_shift_accum.http_api import create_server


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    coord = GantryShiftCoordinator(db_path=db_path)
    try:
        s1_records = coord.replayer.generate_synthetic_shift(
            "2026-12-09-DAY", shift_seq=1, count=18, include_idle=True, include_future=True
        )
        s1_res = coord.commit_shift(
            records=s1_records,
            horizon=ShiftHorizon(cutoff_shift_seq=1, cutoff_epoch_ms=2_000_000_000_000),
            expected_lock_rev=0,
            idempotency_key="demo-shift-1",
            micro_batch_size=4,
        )
        new_rule, rev_pub, _ = coord.publish_rule_version(
            expected_lock_rev=s1_res["receipt"]["lock_rev"],
            tariff_scale=1.08,
            hoist_efficiency_factor=0.90,
            notes="peak-tariff-shift-2",
        )
        s2_records = coord.replayer.generate_synthetic_shift(
            "2026-12-09-SWING", shift_seq=2, count=14, include_idle=True
        )
        s2_res = coord.commit_shift(
            records=s2_records,
            horizon=ShiftHorizon(cutoff_shift_seq=2, cutoff_epoch_ms=2_000_000_000_000),
            expected_lock_rev=rev_pub,
            idempotency_key="demo-shift-2",
            micro_batch_size=3,
        )
        rollback_out, evicted = coord.rollback_rule_version(
            target_version=1,
            expected_lock_rev=s2_res["receipt"]["lock_rev"],
            reason="demo_tariff_reversion",
        )
        retract_res = coord.retract_crane_shard(
            shift_id="2026-12-09-DAY",
            crane_id="GC-03",
            expected_lock_rev=rollback_out.lock_rev,
            idempotency_key="demo-retract-gc03",
        )
        return {
            "command": "demo",
            "shift_1": s1_res,
            "published_rule_version": new_rule.rule_version,
            "shift_2_before_rollback": s2_res,
            "rollback": {
                "target_version": rollback_out.target_version,
                "isolated_checkpoints": rollback_out.isolated_checkpoints,
                "restored_weights": list(rollback_out.restored_weights),
                "evicted_buffers": list(evicted),
            },
            "retraction": retract_res,
            "final_state": coord.get_state_summary(),
        }
    finally:
        coord.close()


def run_bench(items: int, micro_batch_size: int) -> dict[str, object]:
    replayer = CraneAuditReplayer()
    res = replayer.run_bench(items=items, micro_batch_size=micro_batch_size)
    return {"command": "bench", **res.to_dict()}


def run_fault_replay() -> tuple[int, dict[str, object]]:
    replayer = CraneAuditReplayer()
    report = replayer.verify_parity_suite()
    code = 0 if report.all_passed else 1
    return code, {"command": "fault-replay", **report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gantry_shift_accum",
        description="Bulk terminal gantry crane shift energy reduction and rule rollback CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end terminal shift, rollback, and shard retraction demo")
    p_demo.add_argument("--db", default=":memory:", help="SQLite WAL path or :memory:")

    p_bench = sub.add_parser("bench", help="Measure O(N) latency and tracemalloc peak memory")
    p_bench.add_argument("--items", type=int, default=1000, help="Number of synthetic crane cycles")
    p_bench.add_argument("--batch-size", type=int, default=25, help="Micro-batch width")

    sub.add_parser("fault-replay", help="Execute parity, zero-masking, scale, and rollback fault replay")

    p_serve = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--db", default="gantry_shift.sqlite", help="SQLite WAL path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "demo":
        payload = run_demo(db_path=args.db)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if args.subcommand == "bench":
        payload = run_bench(items=args.items, micro_batch_size=args.batch_size)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if args.subcommand == "fault-replay":
        code, payload = run_fault_replay()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return code
    if args.subcommand == "serve":
        db_path = Path(args.db)
        coord = GantryShiftCoordinator(db_path=db_path)
        server, _ = create_server(coord, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from gantry_shift_accum.cli import main as cli_main
from gantry_shift_accum.coordinator import GantryShiftCoordinator
from gantry_shift_accum.crane_audit_replay.service import CraneAuditReplayer
from gantry_shift_accum.http_api import GantryHttpApp, create_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_healthz_routes_and_not_found(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        app = GantryHttpApp(coord)
        try:
            st, health = app.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st_r, routes = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/shifts/commit", paths)
            self.assertIn("/api/v1/rules/rollback", paths)

            st_404, err = app.dispatch("GET", "/nonexistent/endpoint")
            self.assertEqual(st_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_http_commit_publish_rollback_and_retract_lifecycle(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        app = GantryHttpApp(coord)
        replayer = CraneAuditReplayer()
        try:
            recs = [r.to_dict() for r in replayer.generate_synthetic_shift("S1", 1, 9)]
            st1, c1 = app.dispatch(
                "POST",
                "/api/v1/shifts/commit",
                {
                    "records": recs,
                    "cutoff_shift_seq": 1,
                    "cutoff_epoch_ms": 2_000_000_000_000,
                    "expected_lock_rev": 0,
                    "idempotency_key": "http-s1",
                },
            )
            self.assertEqual(st1, 200)
            rev1 = c1["receipt"]["lock_rev"]

            st_pub, pub = app.dispatch(
                "POST",
                "/api/v1/rules/publish",
                {"expected_lock_rev": rev1, "tariff_scale": 1.15},
            )
            self.assertEqual(st_pub, 200)
            self.assertEqual(pub["rule_version"], 2)

            st_rb, rb = app.dispatch(
                "POST",
                "/api/v1/rules/rollback",
                {"target_version": 1, "expected_lock_rev": pub["lock_rev"]},
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["target_version"], 1)

            st_ret, ret = app.dispatch(
                "POST",
                "/api/v1/shards/retract",
                {
                    "shift_id": "S1",
                    "crane_id": "GC-02",
                    "expected_lock_rev": rb["lock_rev"],
                    "idempotency_key": "http-ret-1",
                },
            )
            self.assertEqual(st_ret, 200)
            self.assertTrue(ret["recomputed"])
        finally:
            coord.close()

    def test_http_conflict_returns_409(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        app = GantryHttpApp(coord)
        try:
            st, body = app.dispatch(
                "POST",
                "/api/v1/rules/publish",
                {"expected_lock_rev": 99, "tariff_scale": 1.1},
            )
            self.assertEqual(st, 409)
            self.assertEqual(body["error"], "OptimisticLockConflictError")
        finally:
            coord.close()

    def test_http_audit_replay_and_ledger_state(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        app = GantryHttpApp(coord)
        try:
            st_a, audit = app.dispatch("POST", "/api/v1/audit/replay", {})
            self.assertEqual(st_a, 200)
            self.assertTrue(audit["all_passed"])

            st_l, ledger = app.dispatch("GET", "/api/v1/ledger/state")
            self.assertEqual(st_l, 200)
            self.assertEqual(ledger["active_rule_version"], 1)
        finally:
            coord.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        coord = GantryShiftCoordinator(":memory:")
        server, _ = create_server(coord, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["service"], "gantry_shift_accum")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_and_fault_replay_exit_zero(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["command"], "demo")

        buf_fr = io.StringIO()
        with redirect_stdout(buf_fr):
            rc_fr = cli_main(["fault-replay"])
        self.assertEqual(rc_fr, 0)
        fr_out = json.loads(buf_fr.getvalue())
        self.assertTrue(fr_out["all_passed"])

    def test_cli_bench_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "200", "--batch-size", "20"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["command"], "bench")
        self.assertEqual(out["items"], 200)
        self.assertGreater(out["peak_memory_kb"], 0.0)


if __name__ == "__main__":
    unittest.main()

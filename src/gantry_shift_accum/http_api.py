from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from gantry_shift_accum.berth_crane_intake.contracts import CraneCycleRecord, ShiftHorizon
from gantry_shift_accum.coordinator import GantryShiftCoordinator
from gantry_shift_accum.terminal_wal_ckpt.contracts import (
    IdempotencyConflictError,
    OptimisticLockConflictError,
    VersionMismatchError,
    VersionNotFoundError,
    WalStorageError,
)

ROUTE_TABLE = (
    {"method": "GET", "path": "/healthz"},
    {"method": "GET", "path": "/routes"},
    {"method": "GET", "path": "/api/v1/ledger/state"},
    {"method": "POST", "path": "/api/v1/shifts/commit"},
    {"method": "POST", "path": "/api/v1/rules/publish"},
    {"method": "POST", "path": "/api/v1/rules/rollback"},
    {"method": "POST", "path": "/api/v1/shards/retract"},
    {"method": "POST", "path": "/api/v1/audit/replay"},
)


class GantryHttpApp:
    """Thread-safe JSON request dispatcher backed by GantryShiftCoordinator."""

    def __init__(self, coordinator: GantryShiftCoordinator) -> None:
        self.coordinator = coordinator
        self._lock = threading.Lock()

    def dispatch(self, method: str, raw_path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        path = urlparse(raw_path).path
        body = payload or {}
        try:
            if method == "GET" and path == "/healthz":
                state = self.coordinator.store.get_state()
                return 200, {
                    "status": "ok",
                    "service": "gantry_shift_accum",
                    "active_rule_version": state.active_rule.rule_version,
                    "lock_rev": state.lock_rev,
                }
            if method == "GET" and path == "/routes":
                return 200, {"routes": list(ROUTE_TABLE)}
            if method == "GET" and path == "/api/v1/ledger/state":
                with self._lock:
                    return 200, self.coordinator.get_state_summary()
            if method == "POST" and path == "/api/v1/shifts/commit":
                records = [CraneCycleRecord.from_dict(r) for r in body["records"]]
                horizon = ShiftHorizon(
                    cutoff_shift_seq=int(body["cutoff_shift_seq"]),
                    cutoff_epoch_ms=int(body["cutoff_epoch_ms"]),
                )
                with self._lock:
                    res = self.coordinator.commit_shift(
                        records=records,
                        horizon=horizon,
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        idempotency_key=str(body["idempotency_key"]),
                        micro_batch_size=int(body["micro_batch_size"]) if "micro_batch_size" in body else None,
                    )
                return 200, res
            if method == "POST" and path == "/api/v1/rules/publish":
                with self._lock:
                    new_rule, new_rev, evicted = self.coordinator.publish_rule_version(
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        tariff_scale=float(body["tariff_scale"]) if "tariff_scale" in body else None,
                        hoist_efficiency_factor=(
                            float(body["hoist_efficiency_factor"]) if "hoist_efficiency_factor" in body else None
                        ),
                        baseline_kwh_offset=(
                            float(body["baseline_kwh_offset"]) if "baseline_kwh_offset" in body else None
                        ),
                        overload_ton_limit=(
                            float(body["overload_ton_limit"]) if "overload_ton_limit" in body else None
                        ),
                        wind_halt_mps=float(body["wind_halt_mps"]) if "wind_halt_mps" in body else None,
                        learning_rate=float(body["learning_rate"]) if "learning_rate" in body else None,
                        grad_clip_norm=float(body["grad_clip_norm"]) if "grad_clip_norm" in body else None,
                        coeff_decay=float(body["coeff_decay"]) if "coeff_decay" in body else None,
                        notes=str(body.get("notes", "")),
                    )
                return 200, {
                    "rule_version": new_rule.rule_version,
                    "tariff_hash": new_rule.tariff_hash(),
                    "lock_rev": new_rev,
                    "evicted_buffers": list(evicted),
                }
            if method == "POST" and path == "/api/v1/rules/rollback":
                with self._lock:
                    outcome, evicted = self.coordinator.rollback_rule_version(
                        target_version=int(body["target_version"]),
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        reason=str(body.get("reason", "api_rollback")),
                    )
                return 200, {
                    "target_version": outcome.target_version,
                    "previous_version": outcome.previous_version,
                    "isolated_checkpoints": outcome.isolated_checkpoints,
                    "isolated_shards": outcome.isolated_shards,
                    "restored_weights": list(outcome.restored_weights),
                    "lock_rev": outcome.lock_rev,
                    "evicted_buffers": list(evicted),
                }
            if method == "POST" and path == "/api/v1/shards/retract":
                with self._lock:
                    res = self.coordinator.retract_crane_shard(
                        shift_id=str(body["shift_id"]),
                        crane_id=str(body["crane_id"]),
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        idempotency_key=str(body["idempotency_key"]),
                        reason=str(body.get("reason", "late_shard_retraction")),
                    )
                return 200, res
            if method == "POST" and path == "/api/v1/audit/replay":
                report = self.coordinator.replayer.verify_parity_suite()
                return 200, report.to_dict()
            return 404, {"error": "not_found", "method": method, "path": path}
        except (OptimisticLockConflictError, IdempotencyConflictError, VersionMismatchError) as exc:
            return 409, {"error": type(exc).__name__, "detail": str(exc)}
        except (VersionNotFoundError, WalStorageError, KeyError, TypeError, ValueError) as exc:
            return 400, {"error": type(exc).__name__, "detail": str(exc)}


def make_handler_class(app: GantryHttpApp) -> type[BaseHTTPRequestHandler]:
    class GantryRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status, data = app.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
                return
            status, data = app.dispatch("POST", self.path, payload)
            self._send_json(status, data)

    return GantryRequestHandler


def create_server(
    coordinator: GantryShiftCoordinator,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> tuple[ThreadingHTTPServer, GantryHttpApp]:
    app = GantryHttpApp(coordinator)
    handler_cls = make_handler_class(app)
    server = ThreadingHTTPServer((host, port), handler_cls)
    return server, app

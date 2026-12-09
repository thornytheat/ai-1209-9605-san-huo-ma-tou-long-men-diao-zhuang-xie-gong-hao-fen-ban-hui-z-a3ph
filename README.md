> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# gantry_shift_accum

Dry bulk terminal gantry crane shift energy feature reduction and calibration rollback service built exclusively with the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m gantry_shift_accum.cli demo
PYTHONPATH=src python3 -m gantry_shift_accum.cli bench --items 400
PYTHONPATH=src python3 -m gantry_shift_accum.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m gantry_shift_accum.cli serve --host 0.0.0.0 --port 8000
```

## Capabilities

- **Berth Cycle Intake & Window Fencing**: Slices grab-crane telemetry into ordered shift micro-batches while excluding future-shift records beyond the active evaluation horizon and tagging idle or padded berth slots.
- **Idle-Slot Zero-Contribution Masking**: Masks empty-grab returns, standby intervals, padding slots, and invalid sensor sentinels so inactive records contribute zero weight, zero count, and zero gradient.
- **Deterministic Cross-Crane Energy Reduction**: Guarantees identical statistics and parameter updates across single-item, micro-batch, full-batch, arbitrarily shuffled, and multi-crane sharded execution, while guarding against large meter offsets, extreme load scales, and flat-load variance collapse.
- **Shift Gradient Accumulation & Overload Gating**: Computes shift-level regression gradients for energy consumption (`kwh` vs. grab tonnage, hoist lift height, and trolley travel) with norm clipping, coefficient decay, wind/overload damping, and strict calibration version fencing.
- **SQLite WAL Checkpoint Ledger**: Persists tariff calibration rule versions, shift checkpoints, idempotency receipts, and optimistic concurrency locks (`BEGIN IMMEDIATE`), supporting late crane-shard retraction and version rollback isolation across downstream modules.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18364` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18364/healthz
docker compose down --remove-orphans -v
```

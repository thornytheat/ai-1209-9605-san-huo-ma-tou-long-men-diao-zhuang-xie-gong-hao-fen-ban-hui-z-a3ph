# Architecture Design (`gantry_shift_accum`)

## 1. Subsystem Decomposition

The package is structured as seven physically isolated subpackages arranged in an acyclic dependency graph (`src/gantry_shift_accum/<subsystem>/`), orchestrated by `coordinator.py` and exposed via `cli.py` and `http_api.py`.

1. `berth_crane_intake`: Accepts raw cycle records, enforces evaluation-horizon cutoffs to block future-shift leakage, classifies berth/padding slots, and slices work into deterministic micro-batches.
2. `terminal_wal_ckpt`: Manages SQLite WAL persistence (`PRAGMA journal_mode=WAL`), tariff rule versions, shift checkpoints, idempotency receipts, retracted shard markers, and `BEGIN IMMEDIATE` optimistic lock revisions.
3. `idle_slot_zeroer`: Applies the active calibration rule to compute normalized physical features (`ton_norm`, `lift_norm`, `travel_norm`, `energy_net`), strictly masks inactive/sentinel/padding slots to zero weight, and protects zero-variance buckets.
4. `hoist_energy_merge`: Maintains high-precision commutative shard accumulators indexed by canonical cycle keys, ensuring order-invariant and batch-size-invariant feature moments and extreme-scale energy ratios.
5. `shift_grad_accum`: Evaluates per-shift linear regression gradients against frozen shift-start weights, accumulates micro-batch gradients deterministically, applies L2 norm clipping and coefficient decay, and binds every buffer to its rule version.
6. `overload_berth_gate`: Applies berth wind-halt and overload damping to anomalous crane shards while retaining legitimate heavy-cargo lifts, and enforces a strict version fence before state commit.
7. `crane_audit_replay`: Executes multi-mode parity verification (single-item, micro-batch, full-batch, shuffled, sharded, shard-retraction, and rollback isolation) and `tracemalloc` complexity benchmarks.

## 2. Cross-Module State & Version Propagation

```
terminal_wal_ckpt (rule_version, lock_rev, model_weights)
        │
        ├──> idle_slot_zeroer (rule-calibrated normalization + zero-masking)
        │           │
        │           ▼
        ├──> hoist_energy_merge (version-tagged high-precision shard moments)
        │           │
        │           ▼
        ├──> shift_grad_accum (version-bound shift gradient buffer + step update)
        │           │
        │           ▼
        └──> overload_berth_gate (version fence + wind/overload damping -> commit)
```

When a rule rollback or late crane-shard retraction occurs:
- `terminal_wal_ckpt` records the rollback event in WAL mode, reactivates the target `rule_version`, and marks checkpoints/accumulators from superseded versions as `ISOLATED_ROLLBACK`.
- `overload_berth_gate` rejects any staged gradient buffer or shard state whose `rule_version` or `tariff_hash` mismatches the currently active ledger rule.
- `GantryShiftCoordinator` resets in-memory staged accumulators and replays only non-retracted, active-version shards, preventing residual contamination from rolled-back calibrations.

## 3. Concurrency & Durability

- All state mutations acquire `BEGIN IMMEDIATE` transactions in SQLite WAL mode with `busy_timeout = 5000 ms`.
- Every mutation validates `expected_lock_rev` against the persisted `lock_rev` counter, returning a conflict error on stale writes.
- Every commit requires an `idempotency_key` paired with a canonical payload digest; duplicate submissions with matching digests return the persisted receipt without re-applying gradient updates, while mismatched digests for an existing key are rejected.

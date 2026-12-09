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

Every shift checkpoint persists its `base_weights` (the pre-shift ledger weights),
and every tariff rule version persists the weights it was activated with. The
committed checkpoints of one rule version therefore form a self-anchored chain
that can be rewound and replayed from any position deterministically.

When a rule rollback or late crane-shard retraction occurs:
- `terminal_wal_ckpt` records the rollback event in WAL mode, reactivates the target `rule_version`, and marks checkpoints/accumulators from superseded versions as `ISOLATED_ROLLBACK`.
- The rollback restores only the target version's own accounting: its latest `COMMITTED` checkpoint (reactivating that version's own previously isolated checkpoints, whose chain from the version's activation base is still intact), else the version's stored activation weights. Weights produced under any other rule version are never re-attached.
- `overload_berth_gate` rejects any staged gradient buffer or shard state whose `rule_version` or `tariff_hash` mismatches the currently active ledger rule.
- `GantryShiftCoordinator` resets in-memory staged accumulators and replays only non-retracted, active-version shards, preventing residual contamination from rolled-back calibrations.

## 3. Chain Corrections (Retraction, Late Re-Report, Out-of-Order Commit)

Retracting a crane shard, re-reporting a shift with late records, or committing a
shift behind the committed chain tail all take the same correction path:

1. **Rewind**: anchor at the weights in effect immediately before the affected
   shift (its stored `base_weights`, else the preceding committed checkpoint,
   else the version's activation weights).
2. **Recompute**: the affected shift is re-verified with the exact same
   normalize → reduce → gate → gradient routine as a fresh commit, so energy
   statistics, coefficients, and gate alerts match a same-version full-shift
   verification bit-for-bit. Retracted shards are excluded; re-reported records
   are merged with the stored shard payloads (new records win on `record_id`).
3. **Replay**: every later committed shift of the same rule version is
   re-verified in chain order from its stored shard payloads. Shifts whose
   payloads can no longer be verified are marked `STALE` (untrustworthy) and
   excluded from the official chain; fully retracted shifts are marked
   `RETRACTED` and pass weights through; all other shifts keep settling.
4. **Apply atomically**: retraction markers, recomputed checkpoints, `STALE` /
   `RETRACTED` markings, the final ledger weights, and the idempotency receipt
   commit in a single `BEGIN IMMEDIATE` transaction with exactly one `lock_rev`
   increment. Across crashes, restarts, or concurrent rollbacks, the official
   ledger therefore always reflects exactly one complete accounting pass, and
   retries with the same idempotency key return the stored receipt.

Checkpoint trustworthiness surfaced by `GET /api/v1/ledger/state`:
`COMMITTED` (trustworthy, part of the official chain), `ISOLATED_ROLLBACK`
(superseded version), `RETRACTED` (withdrawn shift), `STALE` (correction
pending source data; heals automatically when the missing records are
re-reported).

## 4. Concurrency & Durability

- All state mutations acquire `BEGIN IMMEDIATE` transactions in SQLite WAL mode with `busy_timeout = 5000 ms`.
- Every mutation validates `expected_lock_rev` against the persisted `lock_rev` counter, returning a conflict error on stale writes.
- Every commit requires an `idempotency_key` paired with a canonical payload digest; duplicate submissions with matching digests return the persisted receipt without re-applying gradient updates, while mismatched digests for an existing key are rejected.
- The coordinator serializes its read-plan-apply sequences with an in-process lock; the WAL `lock_rev` checks remain the cross-process guard, so a concurrent rollback or correction surfaces as a `409` conflict instead of a mixed ledger.

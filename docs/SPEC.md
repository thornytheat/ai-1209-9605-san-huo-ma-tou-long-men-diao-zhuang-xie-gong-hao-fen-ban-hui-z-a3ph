# Technical Specification (`gantry_shift_accum`)

## 1. Domain Scope

`gantry_shift_accum` processes bulk-cargo gantry crane duty-cycle telemetry across berths and work shifts (`shift_id`, `shift_seq`, `crane_id`, `cycle_seq`) to maintain linear energy-consumption regression parameters (`w_ton`, `w_lift`, `w_travel`) under versioned tariff and hoist calibration rules.

## 2. Core Data Contracts

### 2.1 Crane Cycle Record (`berth_crane_intake`)

| Field | Type | Semantics |
|---|---|---|
| `record_id` | `str` | Unique telemetry cycle identifier |
| `shift_id` | `str` | Shift identifier (e.g. `2026-12-09-DAY`) |
| `shift_seq` | `int` | Monotonic shift index for window ordering |
| `crane_id` | `str` | Gantry crane identifier (e.g. `GC-01`) |
| `cycle_seq` | `int` | Grab cycle sequence within shift and crane |
| `cycle_ts_ms` | `int` | Cycle completion timestamp in epoch milliseconds |
| `grab_tons` | `float` | Net bulk cargo tonnage lifted (`<= 0` indicates empty grab) |
| `hoist_height_m` | `float` | Vertical hoist distance in meters |
| `trolley_span_m` | `float` | Horizontal trolley travel distance in meters |
| `energy_kwh` | `float` | Measured crane electrical consumption in kWh |
| `wind_mps` | `float` | Ambient berth wind speed in m/s |
| `slot_kind` | `str` | `ACTIVE`, `IDLE_BERTH`, `EMPTY_RETURN`, or `PADDING` |
| `is_valid` | `bool` | Telemetry validity flag |

### 2.2 Tariff Rule Version (`terminal_wal_ckpt`)

| Field | Type | Semantics |
|---|---|---|
| `rule_version` | `int` | Strictly monotonic calibration rule version |
| `tariff_scale` | `float` | Energy scaling multiplier applied during normalization |
| `hoist_efficiency_factor` | `float` | Mechanical hoist efficiency calibration factor |
| `baseline_kwh_offset` | `float` | Fixed auxiliary crane power offset per cycle |
| `overload_ton_limit` | `float` | Grab overload threshold in metric tons |
| `wind_halt_mps` | `float` | Wind-speed damping threshold in m/s |
| `learning_rate` | `float` | Parameter update step rate |
| `grad_clip_norm` | `float` | Maximum L2 norm for shift gradient step |
| `coeff_decay` | `float` | L2 regularization decay per shift commit |

## 3. Numerical Invariants

1. **Zero-Contribution Masking**: Records marked `PADDING`, `IDLE_BERTH`, `EMPTY_RETURN`, `is_valid=False`, non-positive `grab_tons`, negative physical lengths, missing sentinel values (`-9999.0`, `-1.0`), or non-finite values MUST yield zero effective weight and zero impact on counts, means, variances, gradients, and updated weights.
2. **Horizon Isolation**: Any cycle with `shift_seq > cutoff_shift_seq` or `cycle_ts_ms > cutoff_epoch_ms` is quarantined as a future-shift record prior to normalization.
3. **Execution-Mode Equivalence**: For a fixed `rule_version` and starting weights, single-item streaming, micro-batch slicing of arbitrary width, full-batch ingestion, input permutation, and multi-crane shard merging produce equivalent reduced statistics and identical updated model coefficients.
4. **Scale & Offset Robustness**: Large cumulative meter offsets (e.g. `1e12` kWh) and extreme feature magnitudes (`1e120` or `1e-120`) must remain finite and preserve small relative variations without division-by-zero on single-sample or constant-load batches.
5. **Version Rollback & Shard Retraction**: Rolling back to an earlier `rule_version` isolates accumulated buffers and checkpoints belonging to superseded versions and restores only the target version's own coefficients (its latest committed checkpoint, else its activation-time weights). Retracting a late or faulty crane shard — or re-reporting a shift with late records — rewinds to the shift's pre-shift weights and atomically replays every later same-version shift, so recomputed energy statistics, coefficients, and gate alerts are identical to a same-version full-shift verification, and the official ledger always reflects exactly one complete accounting pass.

## 4. HTTP Endpoints

- `GET /healthz`: Liveness and active rule version probe.
- `GET /routes`: Registered endpoint inventory.
- `GET /api/v1/ledger/state`: Current active rule version, lock revision, model weights, and committed shift summaries.
- `POST /api/v1/shifts/commit`: Validate, normalize, reduce, gate, and commit a shift cycle batch under optimistic locking and idempotency key deduplication.
- `POST /api/v1/rules/publish`: Activate a new tariff calibration rule version.
- `POST /api/v1/rules/rollback`: Revert to a prior rule version and isolate stale states.
- `POST /api/v1/shards/retract`: Retract a crane shard from a committed shift and recompute state.
- `POST /api/v1/audit/replay`: Execute parity replay checks on a submitted cycle payload.

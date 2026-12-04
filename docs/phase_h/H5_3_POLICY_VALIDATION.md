# Phase H5.3 — Policy Validation Rules

**Status:** `PASS`

`MetaPolicyAdapter.validate_raw_output` enforces:
1. `observation_dim == 104` and `action_space_size == 9`.
2. Strategy keys must belong to `ACTION_SPACE_MAPPING` (`QP-01..QP-04`, `SP-01..SP-04`, `NO_TRADE`).
3. All weights must be finite numbers in `[0.0, 1.0]` with total sum in `[0.95, 1.05]`.
4. `MarketStateSnapshot.data_freshness` must not be `UNAVAILABLE`, `INVALID`, or `STALE`.
5. Any violation marks `valid = False` and triggers `FallbackPolicy` without silently repairing malformed weights.

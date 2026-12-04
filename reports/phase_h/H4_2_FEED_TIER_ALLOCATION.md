# Phase H4.2 — Feed-Tier Allocation Engine

## 1. Implementation (`intelligence_service/flow_engine/feed_tier_allocator.py`)

Mutually exclusive assignment across 4 tiers:
1. **`WS_FULL_LIVE`** (`<= 500` unique instrument keys): prioritized deterministically by F&O membership, explicit watchlist, validated activity rank (never invented), and `symbol_id ASC`.
2. **`TREDYE_FO`**: Tredye F&O symbols not already allocated to `WS_FULL_LIVE`.
3. **`REST_POLL_ROTATED`**: remaining Upstox REST-supported `NSE_EQ` instruments (note: REST snapshots do not provide tick-level aggressor, CVD, or order-book metrics).
4. **`UNAVAILABLE`**: unsupported or inactive instruments.

## 2. Live Allocation Counts Persisted in `nse_universe_registry`

With default `ws_cap = 500` and F&O-first priority:
- **`WS_FULL_LIVE`:** `500` (includes all `218` F&O symbols + `282` deterministic NSE equities)
- **`TREDYE_FO`:** `0` (all `218` F&O symbols fit inside the `500`-key WS cap; verified with `ws_cap = 100` in tests that overflow `118` F&O symbols route to `TREDYE_FO`)
- **`REST_POLL_ROTATED`:** `2,266` (`2,766 - 500`)
- **`UNAVAILABLE`:** `0` (verified with synthetic `BSE_EQ` record in tests)

# Phase H4.2 — Final Report

## 1. Overall Status

- **Verdict:** **PASS** — Database schema migrated, 2,766-equity NSE universe loaded, mutually exclusive feed-tier allocations persisted, REST rotation scheduler & Redis universe cache implemented and verified.

## 2. Key Metrics

- **Discovered / Valid / Duplicate / Rejected:** `2,766` / `2,766` / `0` / `0` (second-run DB sync: `inserted = 0`, `updated = 2,766`)
- **Feed-Tier Allocation (`ws_cap = 500`):**
  - `WS_FULL_LIVE`: `500` (includes all `218` F&O symbols)
  - `TREDYE_FO`: `0` (`118` verified when `ws_cap = 100`)
  - `REST_POLL_ROTATED`: `2,266`
  - `UNAVAILABLE`: `0`
- **REST Rotation Policy:** `<= 400` keys/batch, `live_enabled = False` in CI, `Retry-After` + bounded exponential backoff, duplicate batch suppression.
- **Redis Verification:** Live `stratyn-redis` (`6379`) `set_tier_counts` / `get_tier_counts` verified (`{"WS_FULL_LIVE": 500, "REST_POLL_ROTATED": 2266}`), plus outage isolation.
- **Test Suites:** H4.2 (`6 passed`), H3 (`8 passed`), Phase G (`16 passed`), Rust (`11 passed`).
- **`PAPER_TRADING_ONLY`:** Enforced `True` in Python, Rust, and SQL.
- **Protected Artifact Hashes (Unchanged):**
  - `Data/Raw/indian-market-historical-ohlcv.csv`: `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`
  - `Data/meta_rl/hybrid_experience_eval30.parquet`: `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1`
  - `artifacts/ml/v2/datasets/v2_panel_master.parquet`: `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87`
  - `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip`: `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8`

## 3. Known Limitations & Recommendation

- Exact account-level Upstox REST rate limits are not exposed locally; conservative configurable polling budgets must be tuned in production.
- **Recommendation:** Ready to proceed to **Phase H4.3 (Tredye Adapters & Market Flow Intelligence Engine)** upon user approval.

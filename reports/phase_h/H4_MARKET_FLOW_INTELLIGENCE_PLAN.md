# Phase H4 — Market Flow Intelligence Verification & Architecture Plan

## 1. Source-Verified Feed Coverage & Limits (`D:\tredye-noti-audit`)

| Dimension | Source Evidence | Verified Fact |
| :--- | :--- | :--- |
| **NSE Equity Universe** | `data/upstox-instruments-map.json`, `src/upstox/client.js:521` | **2,766** NSE equities (`segment === 'NSE_EQ' && instrument_type === 'EQ'`), storing `sym`, `key`, `exchangeToken`, `name`, `isin`, `lotSize`. |
| **Upstox WebSocket V3 Cap** | `src/upstox/client.js:783, 811-818` | Hard-capped at **500 keys** (`keys.slice(0, 500)`), subscribed in batches of **100** in `mode: 'full'`. Cannot simultaneously WS-stream all 2,766 NSE equities. |
| **Upstox REST Quotes** | `src/upstox/client.js:573-577` | `fetchQuotes` chunks `/v2/market-quote/quotes` at **400 keys/request** (Upstox API max 500 keys/request). |
| **Tredye Current Universe** | `src/tredye/client.js:275`, `data/last-live-snapshot.json`, `src/service/flow-service.js:432` | Currently processes **218** F&O stocks (`flowData.stocks.filter(s => s.fo)`), and only fetches Upstox quotes / WS for those 218 symbols. |
| **Polling & Rate Limits** | `src/service/flow-service.js:495, 607`, `src/tredye/client.js:147, 192` | `pollIntervalSec` clamped to `15..300s` (default `60s`); HTTP `429` triggers `retry-after` backoff (`30s`/`60s`); `candleCache` + `candleInFlight` deduplicate Upstox candle calls. |
| **Missing Data & Neutrality** | `src/engine/flow.js:44-119`, `src/engine/aggressor.js:40` | `evaluateConfluence` drops `null`/non-finite inputs and applies `NEUTRAL_BANDS` (`pricePct: 0.03`, `buyPct: 1`, `imbPct: 2`, `cvdVolFrac: 0.001`) so missing buy data is **never** counted as bearish. `AggressorTracker` enforces `minSamples = 20`. |

## 2. Architectural Design for Full NSE Coverage Without Violating Upstox Limits

1. **NSE Universe Manager (`intelligence_service` + TimescaleDB `instruments`):**
   - Loads all **2,766** canonical NSE equities from `upstox-instruments-map.json` (never hardcoded to NIFTY 50).
   - Tracks per-instrument status: `supported` (`NSE_EQ`), `feed_tier` (`WS_FULL_LIVE` <= 500 prioritized symbols, `REST_POLL_ROTATED` for remaining equities, `TREDYE_FO` for the 218 F&O symbols, or `UNAVAILABLE`), `last_exchange_ts_utc`, `last_receive_ts_utc`, and `freshness_status` (`LIVE | DELAYED | STALE | UNAVAILABLE`).
2. **Market Flow Intelligence Engine:**
   - Normalizes aggressor buy/sell volume, CVD, `buy_pct` / `sell_pct` (only when `buy_pct` is valid & finite), order-book imbalance, rupee flow, VWAP, POC, flow strength score, and causal Order-Block context.
   - **Strict Dominance Rule:** A stock is counted in `buying_dominance` or `selling_dominance` **only** if it has valid flow data (`n >= 1`, finite price/flow, and not `STALE`/`UNAVAILABLE`). Missing buying data never classifies a stock as selling dominance.
3. **Persistence & Replay (TimescaleDB + Redis + Tredye SQLite):**
   - Tredye Noti's SQLite (`data/tredye-alerts.db`) remains authoritative for Tredye alerts/reminders/outcomes.
   - STRATYN TimescaleDB adds an idempotent `intraday_flow_snapshots` hypertable (UTC `ts_utc`, `symbol_id`, `ltp`, `vwap`, `poc`, `buy_pct`, `cvd`, `imb`, `aggressor_buy_vol`, `aggressor_sell_vol`, `strength_score`, `side`, `feed_tier`, `provenance`) for historical intraday replay, while Redis caches live market-wide & per-stock snapshots with explicit TTLs.
4. **STRATYN Selection & Risk Boundary:**
   - Qualifying Tredye setups enter as `UNVALUATED` `CandidateSignal` (`confidence=None`, `expected_return=None`) and cannot bypass `DeterministicRiskController` or `RiskExecutionBridge` (`PAPER_TRADING_ONLY = True`).
5. **Frontend Dashboards (Rust Gateway-backed, never calling Python/Tredye directly):**
   - **Market-wide Dashboard:** Valid flow coverage count (`valid / 2,766`), buying vs. selling dominance, strongest buyers/sellers, sector-wise flow distribution, intraday market flow trend, market breadth & flow heatmap, and stale/disconnected feed indicators.
   - **Individual Stock Intelligence:** Candlestick chart + VWAP/POC + Order-Block overlays, buying/selling pressure over time, CVD chart, aggressor volume chart, order-book imbalance chart, flow strength/momentum, and historical intraday flow replay.

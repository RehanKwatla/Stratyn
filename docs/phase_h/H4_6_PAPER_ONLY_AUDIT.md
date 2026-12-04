# Phase H4.6 — Paper-Only Invariant Audit (Objective B)

**Status:** `PASS`

## 1. Multi-Layer Enforcement Verification

1. **Rust Gateway (`backend/`):**
   - `Config::from_env` rejects `PAPER_TRADING_ONLY=false` (verified by `test_config_rejects_paper_trading_only_false`).
   - `/api/v1/health` and `/api/v1/status` report `"paper_trading_only": true`.
   - No live brokerage execution routes exist (`/config`, `/orders`, `/execute`, `/broker/order`, `/live/order` all return `405` / non-existent).
2. **Python Intelligence Service (`intelligence_service/`):**
   - `PAPER_TRADING_ONLY = True` enforced in `RiskExecutionBridge` and `POST /api/v1/simulate`.
   - Codebase scan (`rg -n "place_order|upstox\.com/v2/order|kite\.place|zerodha|angelone|dhan|live_order|broker_execute" backend/src intelligence_service frontend integration`) returned **0 matches**.
3. **Database Schema (`TimescaleDB`):**
   - `simulated_orders_ledger` enforces `CHECK ((paper_trading_only = true))` (`simulated_orders_ledger_paper_trading_only_check`), `CHECK ((cost_paid >= 0))`, `CHECK ((fill_price >= 0))`, and `CHECK ((side = ANY (ARRAY['BUY', 'SELL', 'NONE'])))`.

## 2. Live Simulation & Bypass Tests (`POST /api/v1/simulate`)

| Test Case | Request / Condition | Observed Result |
| :--- | :--- | :--- |
| Normal BUY simulation | Valid `ml_v2` candidate, `fill_price=2500.0` | `200 OK`; `paper_trading_only: true`, `execution_status: "FILLED_BUY"`, `persisted: true` |
| Client `paper_trading_only: false` attempt | Added `"paper_trading_only": false` to JSON body | `200 OK`; server ignored override and enforced `"paper_trading_only": true` |
| Invalid fill price | `fill_price: -100.0` | `400 INVALID_REQUEST` (`"Upstream validation error"`) |
| `NO_TRADE` (`direction: 0`) | `direction: 0, raw_score: 0.0` | `200 OK`; `action_taken: "HOLD_CASH"`, `executed: false`, `side: "NONE"`, `execution_status: "BELOW_MIN_TRADE"` |
| `SELL` exit (`direction: -1`) | `direction: -1, current_shares: 10.0, avg_entry_price: 2400.0` | `200 OK`; `approved: true`, `risk_reasons: ["EXIT_EXISTING_POSITION"]`, `side: "SELL"`, `shares_delta: -10.0`, `execution_status: "FILLED_SELL"` |
| `tredye_noti` candidate through SP-05 | `tredye_noti:UNTESTED:RELIANCE:1796396876` | `200 OK`; evaluated by SP-05 (`QUANT_RC_APPROVED`), `paper_trading_only: true` |

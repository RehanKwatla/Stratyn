# Phase H6 — Final Validation Logs & Execution Evidence

**Execution Timestamp:** `2026-12-04T21:40+05:30` (`2026-12-04T16:10Z`)

## 1. Market Lab Feed & Session Evidence

- `GET http://127.0.0.1:8810/api/sm/quote?sym=RELIANCE`:
  ```json
  {"ltp": 1341.6, "time": 1796378321, "prev": 1335.7}
  ```
- `GET http://127.0.0.1:8080/api/v1/paper/market-status`:
  ```json
  {"as_of_ist": "2026-12-04T21:40:12.597395+05:30", "exchange": "NSE", "is_executable": false, "reason": "OUTSIDE_MARKET_HOURS", "state": "CLOSED", "timezone": "Asia/Kolkata"}
  ```
- `GET http://127.0.0.1:8080/api/v1/paper/feed-status`:
  ```json
  {"base_url": "http://127.0.0.1:8810", "cached_quotes": 1, "delayed": 0, "live": 0, "provider": "market_lab", "stale": 1, "subscriptions": 1}
  ```

## 2. Engine Start, H5→H6 Integration, Partial/Full Fills, Cash/P&L, and TP Exit (TimescaleDB)

- `POST /api/v1/paper/start` → `{"engine_status": "RUNNING", "paper_trading_only": true}`
- `POST /api/v1/paper/execute-decision` (`RELIANCE`) → `decision.action: "NO_TRADE"` (live API integration verified)
- Partial Fill (`TCS`, requested `6.0`, `ask_qty: 4.0`): `order_id: "ord-e1dc57fedc9d42"`, `filled: 4.0`, `remaining: 2.0`, cancelled cleanly (`final_status: "CANCELLED"`).
- Full Buy (`INFY`, `10.0` shares, `SL=1300.0`, `TP=1400.0`): `order_id: "ord-924167f43a1442"`, `status: "FILLED"`, `avg_fill_price: 1341.1702`, `cash_after_buy: 81201.28`.
- Target-Price Exit (`ltp=1420.0 >= 1400.0`): automatic `SELL` exit executed, `realized_pnl: 761.45`, `cash_after_exit: 95374.44`, `closed_trades: 1`, `win_rate_pct: 100.0`.

## 3. Service Restart & State Recovery Evidence (Post-Restart Python 8100 + Rust 8080)

- `GET /api/v1/paper/portfolio`: `engine_status: "RUNNING"`, `available_cash: 95374.44`, `realized_pnl: 761.45`, `open_positions_count: 1`, `paper_trading_only: true`
- `GET /api/v1/paper/orders`: `count: 3`
- `GET /api/v1/paper/fills`: `count: 3`
- `GET /api/v1/paper/trades`: `count: 1`
- `GET /api/v1/paper/performance`: `closed_trades_count: 1`, `wins: 1`, `losses: 0`, `win_rate_pct: 100.0`, `realized_pnl: 761.45`, `total_slippage_amount: 16.4798`, `total_transaction_costs: 37.0838`

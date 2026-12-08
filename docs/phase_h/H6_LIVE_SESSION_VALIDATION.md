# Phase H6 — Live Market Paper Trading Validation (`H6_LIVE_SESSION_VALIDATION.md`)

## 1. Date & Session Time

- **Date:** 8 December 2026
- **Session Window (IST):** `11:19:57` – `11:21:54 IST` (`05:49:57` – `05:51:54 UTC`)
- **NSE Session Status (`/api/v1/paper/market-status`):** `state: "OPEN"`, `is_executable: true`, `reason: "REGULAR_TRADING_SESSION"`, `timezone: "Asia/Kolkata"`

## 2. Market Lab Live Feed Observations (`127.0.0.1:8810`)

Four successive `GET /api/sm/quote?sym=RELIANCE` observations collected at ~15-second intervals:

| Sample | LTP (INR) | Prev Close | Provider Time (IST) | Receipt Time (UTC) | Age (s) |
| :---: | :---: | :---: | :--- | :--- | :---: |
| 1 | `1332.7` | `1339.0` | `2026-12-08T11:20:11+05:30` | `2026-12-08T05:50:13.678050+00:00` | `2.68` |
| 2 | `1333.3` | `1339.0` | `2026-12-08T11:20:27+05:30` | `2026-12-08T05:50:29.073900+00:00` | `2.07` |
| 3 | `1333.6` | `1339.0` | `2026-12-08T11:20:43+05:30` | `2026-12-08T05:50:44.354747+00:00` | `1.35` |
| 4 | `1333.8` | `1339.0` | `2026-12-08T11:20:50+05:30` | `2026-12-08T05:50:59.762541+00:00` | `9.76` |

- `GET /api/sm/live?paths=0`: `market: "open"`, `stocks_count: 218`, `indices_keys: ["NIFTY", "BANKNIFTY", "SENSEX"]`.
- **Note:** Market Lab provides Yahoo Finance-delayed (`~1.35s–9.76s` observed age) HTTP polling without bid/ask depth or direct exchange WebSocket ticks.

## 3. Feed Freshness Classifications

- `GET /api/v1/paper/feed-status` (after `RELIANCE` refresh): `{"base_url": "http://127.0.0.1:8810", "cached_quotes": 1, "delayed": 0, "live": 1, "provider": "market_lab", "stale": 0, "subscriptions": 1}`.

## 4. Service Health

- `GET /api/v1/health`: `status: "ok"`, `paper_trading_only: true`, `checks: {"timescaledb": "ok", "redis": "ok", "python_intelligence": "ok", "market_lab": "ok"}`.
- `GET /api/v1/status`: `gateway: "HEALTHY"`, `python_intelligence: "HEALTHY"`, `timescaledb: "HEALTHY"`, `redis: "HEALTHY"`, `tredye_noti: "HEALTHY"`.

## 5. Engine Status

- Initial `GET /api/v1/paper/status`: `engine_status: "PAUSED"`, `paper_trading_only: true`.
- `POST /api/v1/paper/start`: `{"engine_status": "RUNNING", "paper_trading_only": true}`.
- Post-test `POST /api/v1/paper/pause`: `{"engine_status": "PAUSED", "paper_trading_only": true}`.

## 6. H5 Decision & 7. SP-05 Decisions

- **`POST /api/v1/orchestration/decide` (`RELIANCE`, `include_market_lab=true`, `include_tredye=true`):**
  - `200 OK`, `decision_id: "dec-15edddc36d7f4c8b"`, `action: "BUY"`, `selected_strategy: "TREDYE_UNTESTED"`
  - `source_attribution`: `{"market_lab": 23, "ml_v2": 4, "quant": 4, "tredye_noti": 1}`
  - `sp05_risk_classification`: `"LOW"`, `risk_approved: true`, `risk_reasons: ["QUANT_RC_APPROVED"]`, `paper_trading_only: true`.
  - Retrieved from TimescaleDB via `GET /api/v1/orchestration/decisions/dec-15edddc36d7f4c8b`.
- **`POST /api/v1/paper/execute-decision` (`RELIANCE`, `MARKET`):**
  - `200 OK`, `decision_id: "dec-41256ab45e574fb5"`, `decision.action: "NO_TRADE"`, `order: null`, `paper_trading_only: true`.
  - **Finding:** `paper_execute_decision` (`intelligence_service/routes/paper.py`) calls `generate_candidates(..., include_market_lab=True)` without appending `flow_engine` (`tredye_noti`) candidates, resulting in `bullish_score: 0.024374 < 0.05` (`NO_TRADE`) while `/orchestration/decide` (with Tredye) returned `BUY`. Per validation rules, no trade was forced.

## 8. Order Lifecycle & 9. Fill Evidence & 10. Portfolio Accounting

- No new `RELIANCE` order was created during the `11:21 IST` HTTP `execute-decision` call because `decision.action` was `NO_TRADE`.
- Existing persisted portfolio state in `/api/v1/paper/{portfolio,positions,orders,fills,trades,performance}` remained intact without reset:
  - `available_cash`: `95374.44`, `realized_pnl`: `761.45`, `open_positions_count`: `1` (`TCS` `4.0` shares @ `1341.1702`), `closed_trades_count`: `1` (`INFY`), `orders`: `3`, `fills`: `3` (`total_slippage_amount: 16.4798`, `total_transaction_costs: 37.0838`).

## 11. Database Verification (`127.0.0.1:5434`)

- `paper_portfolios`: `[("default", 100000.0, 95374.4364, 761.4522, True, "RUNNING")]` (prior to final `pause`).
- `paper_positions`: `[("TCS", 4.0, 1341.1702, "OPEN"), ("INFY", 0.0, 0.0, "CLOSED")]`.
- `paper_orders`: `3` rows; `paper_fills`: `3` rows; `orchestration_decisions`: `4+` rows (matches API responses).

## 12. Paper-Only Safety & Protected Artifact Verification

- `PAPER_TRADING_ONLY=true` verified in `.env`, Rust, Python, and TimescaleDB `CHECK` constraints.
- Unauthenticated `GET /api/v1/paper/status` returned `401`. `POST /api/v1/broker/order` returned `405`.
- All 4 protected SHA-256 hashes matched identically after the live session test:
  - `Data/Raw/indian-market-historical-ohlcv.csv`: `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`
  - `Data/meta_rl/hybrid_experience_eval30.parquet`: `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1`
  - `artifacts/ml/v2/datasets/v2_panel_master.parquet`: `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87`
  - `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip`: `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8`

## 13. Errors, Limitations & Final Verdict

- **Initial Cold Timeout:** First `/orchestration/decide` and `/paper/execute-decision` calls timed out (`504`) while Parquet was cold-loading; subsequent calls succeeded (`200 OK`).
- **H5-to-H6 Parity Gap:** `paper_execute_decision` omitted `tredye_noti` candidates and returned `NO_TRADE`, so a new live-session `RELIANCE` paper fill was not triggered during this session.
- **Final Verdict:** **`PARTIAL — Live data was verified (`11:20 IST`, 4 advancing quotes, `live: 1`, `NSE: OPEN`) and H5 `BUY` (`dec-15edddc36d7f4c8b`) was produced, but `POST /api/v1/paper/execute-decision` returned `NO_TRADE` (omitting Tredye candidates) so a new live-session paper fill was not demonstrated.**

# Phase H6 — Final Validation Checklist & Acceptance Report

## 1. H6 Final Validation Checklist

- [ ] **Verify Market Lab updates during market hours.** — **`BLOCKED` (Outside NSE Market Hours):** Verified live at `21:40 IST` (`2026-12-04T16:10Z`) after NSE close (`15:30 IST`); live intra-session polling during `09:15–15:30 IST` remains unverified until market open.
- [x] **Verify feed timestamps and freshness.** — Live `GET /api/sm/quote?sym=RELIANCE` returned `{"ltp": 1341.6, "time": 1796378321, "prev": 1335.7}` (`15:28:41 IST`); `MarketLabFeedAdapter` and `/api/v1/paper/feed-status` honestly classified it `STALE` with `NSE: CLOSED`.
- [x] **Start the paper engine.** — `POST /api/v1/paper/start` & `GET /api/v1/paper/status` verified `engine_status: "RUNNING"`, `paper_trading_only: true`.
- [x] **Run H5 decision-to-order integration.** — Verified via live `POST /api/v1/paper/execute-decision` and deterministic TimescaleDB-backed `submit_from_decision` (`idempotency_key` deduplication verified).
- [x] **Verify simulated fills and partial fills.** — Verified `PARTIALLY_FILLED` (`4.0/6.0`, `ord-e1dc57fedc9d42`, remaining `2.0` cancelled) and `FILLED` (`10.0`, `ord-924167f43a1442`, `avg_fill_price: 1341.1702`) in TimescaleDB.
- [x] **Verify portfolio cash and P&L.** — Verified cash debit (`81201.28`), exit credit (`95374.44`), `realized_pnl: 761.45`, `total_slippage_amount: 16.4798`, `total_transaction_costs: 37.0838`, and `win_rate_pct: 100.0` (`1` closed trade).
- [x] **Verify stop-loss and target handling.** — Verified automatic `SELL` exit on target hit (`1420.0 >= 1400.0`) in TimescaleDB and unit tests (`test_h6_paper_trading.py`).
- [x] **Restart services and verify recovery.** — Killed and restarted Python (`8100`) and Rust (`8080`); queried `/api/v1/paper/{portfolio,orders,fills,trades,performance}` and confirmed exact state recovery (`95374.44` cash, `761.45` realized P&L, `3` orders, `3` fills, `1` closed trade, `RUNNING` status).
- [x] **Save logs and execution evidence.** — Saved to [H6_FINAL_VALIDATION_EVIDENCE.md](file:///D:/06_MetaRL/docs/phase_h/H6_FINAL_VALIDATION_EVIDENCE.md).
- [x] **Produce final H6 acceptance report.** — This report + [H6_MASTER_FINAL_REPORT.md](file:///D:/06_MetaRL/docs/phase_h/H6_MASTER_FINAL_REPORT.md).

## 2. Final Verdict

**`PARTIAL`** — 9 of 10 checklist items are verified with reproducible live-stack and TimescaleDB evidence (`117/117` automated tests passing, all 4 protected SHA-256 hashes unchanged); item 1 (`Verify Market Lab updates during market hours`) remains pending live observation during NSE trading hours (`09:15–15:30 IST`).

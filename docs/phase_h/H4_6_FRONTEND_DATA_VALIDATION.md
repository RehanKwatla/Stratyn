# Phase H4.6 — Frontend Data Validation Report (Objective E)

**Status:** `PASS`

All 12 routes served by the Rust Gateway (`http://127.0.0.1:8080`) were verified in a live browser (`browser` subagent, host-verified `visited_origins: http://127.0.0.1:8080`, `blocked_origins: none`, zero uncaught JS console errors).

## 1. Locked Gate Verification (Routes 1–12)

- Routes 1–9 (`/`, `/index.html`, `/universe.html`, `/flow.html`, `/stock.html`, `/risk.html`, `/paper.html`, `/events.html`, `/sources.html`) returned `200 OK`, rendered the STRATYN shell with `PAPER ONLY` badge and `STRATYN Workstation Session Unlock` prompt, and made zero failed API requests.
- Routes 10–12 (`/lab.html`, `/sector.html`, `/smart.html`) returned `200 OK` and preserved their original standalone Market Lab UIs without fabricating live numbers when upstream Market Lab (`8810`) is offline.

## 2. Unlocked Authenticated Verification (Routes 1–9, `stratyn_local_dev_key`)

| Route | Verified Live Data & Truthfulness | Result |
| :--- | :--- | :---: |
| `/` & `/index.html` | `HEALTHY`, `SESSION OK`, `PAPER ONLY`; NSE Universe `2766` (`WS: 500`, `REST: 2266`, `Tredye: 0`); `NIFTY 50` shows `HISTORICAL PARQUET`; `SENSEX` & `NIFTY BANK` show `UNAVAILABLE` | `PASS` |
| `/universe.html` | `Total matching: 2766`, `Page 1 / 56` -> `Next` advances to `Page 2 / 56`; search `RELIANCE` filters to `1` (`NSE_EQ\|INE002A01018`, `WS_FULL_LIVE`) | `PASS` |
| `/flow.html` | `RELIANCE`: `BULL`, `LIVE`, `LTP 2928.40`, `Buy% 66.4%`, `CVD 485000`, `Rupee Flow 142.03 Cr`, `VWAP 2911.20`, `POC 2908.50`, `VAL/VAH 2896.00/2934.00`; `Aggressor` shows `UNAVAILABLE` (`Samples: 0 / 20`); `Book Buy %` shows `—` | `PASS` |
| `/stock.html` | `RELIANCE`: Market Context (`Bars 7734`, `Causal Swings 1498`), Tredye Flow (`BULL`, `LIVE`, `2928.40`), SP-05 Risk (`LOW`, `Vol Forecast 0.2810`), all 4 candidate sources (`quant`, `ml_v2`, `23 market_lab`, `tredye_noti`) | `PASS` |
| `/risk.html` | `RELIANCE` SP-05 (`LOW`, `0.2810`, `Suitability 0.728`), Selection (`SELECT`, `SP-02 (5d)`) | `PASS` |
| `/paper.html` | `PAPER TRADING ONLY` banner + `LOCAL SESSION` ledger badge; simulated `RELIANCE` (`fill 1300`, `capital 100000`) -> `paper_trading_only=true`, `APPROVED`, `BUY 31.42`, equity `99938.73` | `PASS` |
| `/events.html` | `GET /api/v1/events/stream` `200 OK` (`text/event-stream`), live `heartbeat` events (`hb-1796397449`..`hb-1796397506`), `CONNECTED` state, `Pause`/`Resume` toggle works | `PASS` |
| `/sources.html` | Services all `HEALTHY`; `RELIANCE` `WS_FULL_LIVE` + 5 `tredye_noti` capabilities (`AGGRESSOR` `UNAVAILABLE`, `CVD`/`ORDER_BLOCKS`/`ORDER_FLOW`/`PRICE` `AVAILABLE` / `DELAYED`) | `PASS` |

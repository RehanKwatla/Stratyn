# Phase H4.1.1 — Demo Isolation Remediation

## 1. Live Paths Identified in `src/service/flow-service.js`

Before remediation, `this.demoMode` / `useDemo` gated Tredye's `fetchOrderFlow()` but did **not** block Upstox REST or WebSocket calls if Upstox credentials were present in `.env` or passed to `TredyeFlowService`:

- `getOrderBlockFunnelSnapshot` (line 209): called `this.upstox.fetchOneDayCandlesBatch(...)` without checking demo state.
- `getStockDetail` (line 350): called `this.upstox.fetchIntradayCandles(...)` without checking demo state.
- `runPollCycle` (line 430): called `this.upstox.fetchQuotes(...)` and `this.ensureUpstoxWebSocket(...)` without checking `!useDemo`.
- `ensureUpstoxWebSocket` (line 750), `updateUpstoxConfig` (line 798), `saveUpstoxAccessToken` (line 838): could initiate a WebSocket connection even when `demoMode === true`.

## 2. Remediation Implemented (`src/service/flow-service.js`)

Added `isDemoActive()` (`Boolean(this.demoMode || this.state?.sourceMode === 'DEMO_REPLAY')`) and gated:
- `getOrderBlockFunnelSnapshot`: `!this.isDemoActive()`
- `getStockDetail`: `!this.isDemoActive()`
- `runPollCycle`: `!useDemo`
- `ensureUpstoxWebSocket`: returns `false` immediately when `this.isDemoActive()`
- `updateUpstoxConfig` & `saveUpstoxAccessToken`: `!this.isDemoActive()`

Live-mode behavior (`demo: false`) is completely preserved.

## 3. Regression Tests (`test/demo-isolation.test.js`)

1. `demo isolation 1: demo mode without credentials makes no live requests` — **PASS** (`32.28ms`)
2. `demo isolation 2: demo mode with synthetic configured credentials still makes no live requests` — **PASS** (`17.76ms`)
3. `demo isolation 3: live mode retains existing Tredye + Upstox behavior (mocked)` — **PASS** (`12.41ms`)

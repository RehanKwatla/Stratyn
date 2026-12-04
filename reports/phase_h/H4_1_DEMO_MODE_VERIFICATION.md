# Phase H4.1 — Demo Mode Verification

## 1. Activation Mechanism (Source-Verified)

- `src/index.js:11-15` parses `process.argv` for `--demo` (`demo: args.has('--demo')`) and `--dry-run` (`dryRun: args.has('--dry-run')`), matching `"demo": "node src/index.js --demo"` in `package.json`.
- `src/service/flow-service.js:387` sets `useDemo = forceDemo || this.demoMode || !this.client.hasCredentials()`.

## 2. Observed Runtime Behavior (`node src/index.js --demo`)

- Started cleanly on `127.0.0.1:4600` with zero Upstox or Tredye credentials configured.
- Loaded offline sample dataset from `data/sample-fixture.js` (`universe=10` stocks).
- `/api/state` reported `sourceMode = "DEMO_REPLAY"`, `authStatus = "DEMO_FORCED"`, `upstox.wsConnected = false`.
- No live Upstox WebSocket connection and no live Tredye authentication were attempted.
- **Note from Source Inspection (`flow-service.js:430`):** If Upstox tokens *were* saved in `.env` while running `--demo`, `if (this.upstox.isConnected() && stocks.length > 0)` does not explicitly check `!useDemo` before calling `fetchQuotes`. In isolated demo environments without Upstox credentials, `isConnected()` is `false`.

# Phase H4.1 — Credential Isolation & Safety Invariants

## 1. Credential Isolation Checks

- **STRATYN `.env` & `.env.example`:** Searched for `UPSTOX` and `TREDYE` — **0 matches**.
- **Public API (`/api/state`, `/api/events`):** `upstox` status exposes only booleans (`configured: false`, `hasApiKey: false`, `hasApiSecret: false`, `hasToken: false`) and never exposes secrets, tokens, or cookies.
- **Console Logs:** No tokens, passwords, or session cookies appeared in stdout/stderr logs.

## 2. STRATYN Safety Invariants

- Rust Gateway port `8080`, Python Intelligence port `8100`, TimescaleDB port `5434` (`stratyn-timescaledb` healthy), Redis port `6379` (`stratyn-redis` healthy), and Tredye sidecar port `4600` remain completely isolated.
- `PAPER_TRADING_ONLY = True` remains enforced in STRATYN; `tredye-noti` has zero brokerage order-placement capability.

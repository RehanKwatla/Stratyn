# Phase H4.6 — Fault Injection & Recovery Report (Objective D)

**Status:** `PASS`

Each dependency was stopped independently while the remaining stack stayed live, then restored and verified.

| Scenario | Fault Injected | Behavior Under Fault | Recovery Verification | Result |
| :--- | :--- | :--- | :--- | :---: |
| **D2: Tredye Sidecar Outage** | Killed `node src/index.js --demo` (`4600`) | `GET /flow/RELIANCE` returned `200` with `classification: "UNAVAILABLE"`, `freshness: "UNAVAILABLE"`, `ltp: null`, `errors: ["TIMEOUT"]`; `GET /candidates/RELIANCE` continued returning `8` `["ml_v2", "quant"]` candidates | Restarted Tredye `--demo`; `flow` recovered to `BULL` / `LIVE` (`ltp: 2928.4`), `candidates` recovered to `9` (`ml_v2`, `quant`, `tredye_noti`) | `PASS` |
| **D1: Python Service Outage** | Killed `uvicorn` (`8100`) | `GET /health` remained `200` with `python_intelligence: "unreachable"`; `GET /candidates/RELIANCE` returned `503 UPSTREAM_UNAVAILABLE`; circuit breaker opened after repeated failures (`"Python intelligence circuit breaker open"`) | Restarted `uvicorn` (`8100`) and waited for CB cooldown (16s); `health` returned `python_intelligence: "ok"` and all intel/flow/universe routes returned `200` | `PASS` |
| **D3: Redis Outage** | `docker stop stratyn-redis` | `GET /health` returned `200` with `status: "degraded"`, `redis: "unreachable"`; `flow`, `candidates`, and `universe` (`2766`) continued returning `200` | `docker start stratyn-redis`; `health` recovered to `status: "ok"`, `redis: "ok"` | `PASS` |
| **D4: TimescaleDB Outage** | `docker stop stratyn-timescaledb` | `GET /health` returned `200` with `status: "degraded"`, `timescaledb: "unreachable"`; `universe` returned `total: 0` (no fabricated rows); `flow` and `candidates` remained `200` | `docker start stratyn-timescaledb`; `health` recovered to `status: "ok"`, `timescaledb: "ok"`, `universe` returned `total: 2766` | `PASS` |

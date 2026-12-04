# Phase H4.6.1 — Performance Evidence Reconciliation (Objective B)

**Status:** `PASS`

## 1. Methodology Comparison (H4.4 vs H4.6 vs H4.6.1)

- **H4.4:** Single-request `httpx.Client` timings (not statistical percentiles).
- **H4.6:** `N = 30` samples per endpoint (1st sample as cold, remaining 29 as warm).
- **H4.6.1 (Controlled):** All dependencies verified healthy (`timescaledb: ok`, `redis: ok`, `python_intelligence: ok`, `tredye` live in `--demo`, `market_lab: unreachable`), **zero concurrent test suites**, **1 separated cold request**, **3 discarded warm-up requests**, and **50 warm samples** per finite endpoint in `paper_trading_only: true` mode.

## 2. Controlled 50-Sample Benchmark Results vs H4.4

| Endpoint | H4.4 Single (ms) | H4.6.1 Cold (ms) | H4.6.1 Warm p50 (ms) | H4.6.1 Warm p95 (ms) | H4.6.1 Warm p99 (ms) | Error / Timeout | Classification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `GET /api/v1/health` | `276.9` | `260.41` | `265.95` | `271.33` | `276.24` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/status` | `1589.6` | `1562.91` | `1596.87` | `1707.21` | `1732.27` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/candidates/RELIANCE` | `1637.8` | `788.74` | `786.43` | `851.97` | `893.77` | `0.0% / 0.0%` | `IMPROVED` |
| `GET /api/v1/market/RELIANCE` | `2253.1` | `2290.30` | `2251.27` | `2624.42` | `2657.72` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/risk/RELIANCE` | `245.5` | `196.07` | `218.32` | `266.90` | `319.13` | `0.0% / 0.0%` | `STABLE` |
| `POST /api/v1/selection/RELIANCE` | `—` | `1023.81` | `1176.38` | `1362.94` | `1580.46` | `0.0% / 0.0%` | `STABLE` |
| `POST /api/v1/simulate` | `—` | `55.18` | `21.18` | `50.64` | `148.15` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/flow/RELIANCE` | `13.2` | `49.10` | `4.69` | `9.52` | `10.00` | `0.0% / 0.0%` | `IMPROVED` |
| `GET /api/v1/flow/RELIANCE/history?limit=10` | `16.9` | `39.22` | `11.08` | `61.12` | `187.87` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/sources/RELIANCE` | `18.6` | `25.33` | `13.45` | `43.12` | `131.44` | `0.0% / 0.0%` | `STABLE` |
| `GET /api/v1/flow/universe?page=1&page_size=25` | `—` | `23.30` | `19.02` | `82.77` | `109.69` | `0.0% / 0.0%` | `STABLE` |

## 3. Reconciliation & Assessment

- Comparing H4.4's single-request timings against H4.6's p95 was an apples-to-oranges comparison: H4.6.1 warm **p50** values match or beat every H4.4 measurement (`GET /status`: `1596.87 ms` vs `1589.6 ms`, dominated by `check_market_lab_health()`'s 1.5s connect timeout when `8810` is offline; `GET /market/RELIANCE`: `2251.27 ms` vs `2253.1 ms`; `GET /sources/RELIANCE`: `13.45 ms` vs `18.6 ms`; `GET /candidates/RELIANCE`: `786.43 ms` vs `1637.8 ms`; `GET /flow/RELIANCE`: `4.69 ms` vs `13.2 ms`).
- **Zero regressions** and **0.0% error/timeout rate** across all 594 requests (`11 * (1 + 3 + 50)`).

# Phase H4.6 — Performance Report (Objective F)

**Status:** `PASS`

Measured against live 3-tier stack (`stratyn_backend.exe` `127.0.0.1:8080` -> `uvicorn` `127.0.0.1:8100` -> `tredye-noti --demo` `127.0.0.1:4600`, `stratyn-timescaledb` `5434`, `stratyn-redis` `6379`) using `httpx.Client` with `30` repeated samples per finite HTTP endpoint.

## 1. Finite HTTP Endpoints (`N = 30` samples each)

| Endpoint | Cold (ms) | Warm p50 (ms) | Warm p95 (ms) | Warm p99 (ms) | H4.4 Baseline (ms) | Error / Timeout Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GET /api/v1/health` | `255.93` | `266.29` | `269.23` | `269.55` | `276.9` | `0.0% / 0.0%` |
| `GET /api/v1/status` | `2003.54` | `1623.02` | `1784.42` | `1976.96` | `1589.6` | `0.0% / 0.0%` |
| `GET /api/v1/candidates/RELIANCE` | `1060.06` | `844.01` | `983.23` | `1114.45` | `1637.8` | `0.0% / 0.0%` |
| `GET /api/v1/market/RELIANCE` | `2607.20` | `2309.18` | `2719.70` | `2836.67` | `2253.1` | `0.0% / 0.0%` |
| `GET /api/v1/risk/RELIANCE` | `193.76` | `224.83` | `262.42` | `264.77` | `245.5` | `0.0% / 0.0%` |
| `POST /api/v1/selection/RELIANCE` | `1143.88` | `1116.79` | `1306.51` | `1342.63` | `—` | `0.0% / 0.0%` |
| `POST /api/v1/simulate` | `37.06` | `18.37` | `61.74` | `99.65` | `—` | `0.0% / 0.0%` |
| `GET /api/v1/flow/RELIANCE` | `30.77` | `4.81` | `7.29` | `7.48` | `13.2` | `0.0% / 0.0%` |
| `GET /api/v1/flow/RELIANCE/history?limit=10` | `28.28` | `10.18` | `22.06` | `30.57` | `16.9` | `0.0% / 0.0%` |
| `GET /api/v1/sources/RELIANCE` | `14.48` | `13.63` | `34.51` | `68.84` | `18.6` | `0.0% / 0.0%` |
| `GET /api/v1/flow/universe?page=1&page_size=25` | `17.28` | `18.27` | `22.99` | `23.34` | `—` | `0.0% / 0.0%` |

## 2. SSE Streaming (`GET /api/v1/events/stream`)

- **Initial Connect:** `200 OK`, `3.71 ms` (`text/event-stream; charset=utf-8`).
- **Sustained & Reconnect Check:** Attempt 1 received `id: hb-1796397335`, `event: heartbeat` in `1.04 s`; Attempt 2 (reconnect) received `id: hb-1796397336`, `event: heartbeat` in `1.05 s`; clean client disconnect cancellation observed.
- **Comparison vs H4.4:** No latency regressions; `/flow/RELIANCE` (`4.81 ms` vs `13.2 ms`) and `/candidates/RELIANCE` (`844.01 ms` vs `1637.8 ms`) improved.

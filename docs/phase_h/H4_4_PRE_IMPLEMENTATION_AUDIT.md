# Phase H4.4 — Pre-Implementation Audit

## 1. Rust Gateway Audit (`D:\06_MetaRL\backend`)

- **Existing Modules:** `lib.rs`, `main.rs`, `config.rs`, `error.rs`, `state.rs`, `clients/mod.rs`, `clients/python_intel.rs`, `middleware/auth.rs`, `routes/health.rs`, `routes/intel.rs`.
- **Existing Routes:**
  - Public: `GET /api/v1/health`
  - Protected (Bearer auth): `GET /api/v1/status`, `GET /api/v1/intel/candidates/:symbol`, `GET /api/v1/intel/risk/:symbol`, `POST /api/v1/intel/selection/:symbol`, `POST /api/v1/intel/simulate`, `GET /api/v1/intel/market/:symbol`.
- **Missing H4.4 Routes in Rust:**
  - Canonical `/api/v1/candidates/:symbol`, `/api/v1/market/:symbol`, `/api/v1/risk/:symbol`, `/api/v1/selection/:symbol`, `/api/v1/simulate` aliases alongside `/api/v1/intel/*` for backward compatibility.
  - `/api/v1/flow/:symbol`, `/api/v1/flow/:symbol/history`, `/api/v1/sources/:symbol`, `/api/v1/events/stream`.
  - `/api/v1/status` currently checks auth only; needs to aggregate live Python `/health` status (`HEALTHY | DEGRADED | UNAVAILABLE`) + dependency checks without exposing secrets.
- **Error Contract (`backend/src/error.rs`):** Currently supports `Unauthorized` (`401`), `BadRequest` (`400`), `ServiceUnavailable` (`503`), `BadGateway` (`502`), `Internal` (`500`). Needs `NotFound` (`404`, `NOT_FOUND`), `UpstreamTimeout` (`504`, `UPSTREAM_TIMEOUT`), and `RateLimited` (`429`, `RATE_LIMITED`) plus `INVALID_REQUEST` / `UPSTREAM_UNAVAILABLE` / `UPSTREAM_ERROR` mapping.

## 2. Python Intelligence Service Audit (`D:\06_MetaRL\intelligence_service`)

- **Verified:** `003_source_availability.sql` is applied (`source_capabilities` table exists with 5 rows for `RELIANCE`). `CandidateSignal.source_type` includes `"tredye_noti"` backward-compatibly. `ServiceContainer.flow_engine` (`MarketFlowIntelligenceEngine`) is wired in `main.py`.
- **Gap Found:** `intelligence_service` had internal methods on `MarketFlowIntelligenceEngine` (`analyze_symbol`, `get_latest_snapshot`, `get_source_availability`) but **no HTTP routes** yet for `/intel/flow/{symbol}`, `/intel/flow/{symbol}/history`, `/intel/sources/{symbol}`, or `/intel/events/stream`, and `/health` did not yet report `tredye_noti` status.
- **Minimal Safe Addition:** Add `intelligence_service/routes/flow.py` + `query_flow_history` on `MarketFlowIntelligenceEngine` + `tredye_noti` check in `routes/health.py`, keeping all H3/H4.3 contracts intact.

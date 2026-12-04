# Phase H5.5 — Orchestration API Contracts

**Status:** `PASS`

All endpoints are exposed through the Rust Gateway (`127.0.0.1:8080/api/v1/orchestration/*`) behind `require_bearer_auth` (Bearer + HttpOnly cookie + same-origin CSRF) and proxy to Python (`127.0.0.1:8100/intel/orchestration/*`):

- `POST /api/v1/orchestration/decide` — Validates canonical `symbol`, runs H5.2->H5.5 pipeline with server-owned `PortfolioConstraints`, optionally persists to `orchestration_decisions`, and returns `OrchestrationDecision` (`paper_trading_only: true`).
- `GET /api/v1/orchestration/status` — Returns orchestration health, `paper_trading_only: true`, `sp05_authority: "enforced"`, and `db_connected`.
- `GET /api/v1/orchestration/portfolio` — Returns `PortfolioStateSnapshot`.
- `GET /api/v1/orchestration/decisions?limit=25` — Lists recent persisted `OrchestrationDecision` records.
- `GET /api/v1/orchestration/decisions/:decision_id` — Fetches a specific persisted `OrchestrationDecision` by `decision_id`.

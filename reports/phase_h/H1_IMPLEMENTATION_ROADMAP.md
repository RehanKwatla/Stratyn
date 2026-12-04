# H1 — Implementation Roadmap (H2+ Handoff)

## 1. Sequential Implementation Stages
- **H2 — Infrastructure & Rust Gateway Skeleton:**
  - Install Rust toolchain (`rustup`), create `infra/docker-compose.yml` (TimescaleDB + Redis) and SQL migrations, initialize `backend/` (`Axum` + `Tokio`), implement `/api/v1/health`, auth middleware, and static serving of `frontend/`.
  - **Dependency:** `rustup` installation + Docker running.
- **H3 — Python Intelligence Service & Storage Wiring:**
  - Create `intelligence_service/` (`FastAPI` wrapping `integration/` adapters & `RiskExecutionBridge`), wire TimescaleDB/Redis persistence, expose `/intel/candidates/{symbol}`, `/intel/risk/{symbol}`, `/intel/simulate`.
- **H4 — Event System & Tredy Noti Adapter:**
  - Implement `Tokio` event bus + `/ws/v1/stream`, implement `NotificationPort` trait, and wire **Tredy Noti** *only after user supplies its actual API specification and credentials*.
- **H5 — Frontend Extension (`D:\market-lab-audit\web\` → `frontend/`):**
  - Extend existing vanilla HTML/CSS/JS pages with STRATYN Intelligence, `SP-05` Risk, `CandidateSignal` consensus, and Paper Portfolio ledger views via REST + WS.
- **H6 — Full-Stack Integration Testing & Acceptance:**
  - End-to-end contract, fault-isolation, offline-Market-Lab, stale-feed, and latency tests (`100%` pass, zero protected-hash drift).

## 2. Unresolved Decisions / Risks Requiring Approval Before H2
1. **Tredy Noti API Specification:** Endpoints, auth, payload schema, and delivery semantics are currently unknown.
2. **Rust Toolchain Installation:** `rustc`/`cargo` are not currently installed on this Windows host.
3. **Licensed Live Feed:** Market Lab provides local/Yahoo/NSE-scraped research feeds; commercial/live licensing remains out of scope for paper trading.

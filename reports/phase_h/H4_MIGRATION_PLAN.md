# Phase H4 — Staged Migration & Rollout Plan

## 1. Pre-Migration Prerequisites & Backups

1. **No Destructive Changes:**
   - Do not modify `D:\tredye-noti-audit\data\tredye-alerts.db` schema or delete existing data.
   - Do not drop or recreate existing STRATYN TimescaleDB volumes (`infra_stratyn_timescaledb_data`) or Redis volumes (`infra_stratyn_redis_data`).
   - Record baseline SHA-256 hashes of all protected STRATYN datasets and PPO/ML/Quant checkpoints before starting.
2. **Tredye Noti Dependencies:**
   - Install Node dependencies inside `D:\tredye-noti-audit` (`npm ci`) only when ready to run the sidecar, keeping source code unmodified.

---

## 2. Staged Execution Sequence

| Stage | Scope | Verification Gate | Rollback |
| :--- | :--- | :--- | :--- |
| **Stage 1: Additive DB Migration** | Create `infra/migrations/002_market_flow_schema.sql` (`nse_universe_registry`, `intraday_flow_snapshots` hypertable, `tredye_event_log`) and apply idempotently to `stratyn-timescaledb` (`127.0.0.1:5434`). | `\dt` confirms 3 new tables + hypertable; existing H2/H3 tables untouched. | `DROP TABLE IF EXISTS tredye_event_log, intraday_flow_snapshots, nse_universe_registry;` |
| **Stage 2: Universe Seeding & Adapters** | Implement `integration/candidate_contract.py` (`SourceType` update), `integration/tredye_adapters.py`, and seed 2,766 NSE equities into `nse_universe_registry`. | Unit tests verify 2,766 equities, 500-key WS cap, and missing-data neutrality. | Revert `integration/` files (`git checkout -- integration/`). |
| **Stage 3: Tredye Sidecar & Python Flow API** | Start `tredye-noti` on `127.0.0.1:4600 --demo` (or live if user configures `.env`), add `intelligence_service/routes/flow.py` and storage wiring. | Pytest H4 suite passes (`test_flow_*`, live DB/Redis persistence, offline fault isolation). | Stop Node sidecar; revert `intelligence_service/` changes. |
| **Stage 4: Rust Gateway Flow & Event Bridge** | Add `/api/v1/flow/*` and `/api/v1/notifications/*` routes + `PythonIntelClient` DTOs in `backend/`. | `cargo fmt --check`, `cargo check`, `cargo test` all pass; `401` on unauthenticated calls. | Revert `backend/` changes (`git checkout -- backend/`). |
| **Stage 5: Frontend Flow Dashboards** | Add Market-Wide Flow and Individual Stock Flow views in `frontend/` backed strictly by Rust `/api/v1/*`. | Manual/browser verification against live Rust `8080` → Python `8100` → Tredye `4600`. | Revert `frontend/` changes. |
| **Stage 6: Final Integrity Gate** | Re-run Phase G, H3, and H4 Python suites + Rust `cargo test` + protected SHA-256 hash comparison. | Zero regressions; zero protected artifact hash drift. | N/A |

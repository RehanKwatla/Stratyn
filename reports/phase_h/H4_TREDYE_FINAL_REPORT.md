# Phase H4 — Tredye Noti Acquisition & Integration Audit Final Report

## 1. Executive Summary

- Acquired `https://github.com/RehanKwatla/tredye-noti` cleanly into `D:\tredye-noti-audit` (branch `main`, commit `08f9b9315c7771b80830512f6e78cfc0fc991029`).
- Verified `tredye-noti` is a read-only / alert-only Node.js (`>=22.5`) order-flow & causal order-block notification system (`PORT=4600`) with zero live trade-placement capability.
- Confirmed zero port collisions with STRATYN (`8080`, `8100`, `5434`, `6379`) or Market Lab (`8810`).
- **Recommendation:** Keep `tredye-noti` as an **independent Node.js service** (`127.0.0.1:4600`) with its SQLite store (`data/tredye-alerts.db`) authoritative for internal alerts/outcomes, and integrate into STRATYN via four read-only/contract-normalized adapters (`TredyeDataAdapter`, `TredyeFlowContextAdapter`, `TredyeCandidateAdapter`, `TredyeEventAdapter`).

## 2. Unresolved Decisions Requiring User Approval Before H4 Implementation

1. **`CandidateSignal.source_type` Extension:** `integration/candidate_contract.py` currently defines `SourceType = Literal["quant", "ml_v2", "market_lab"]`. Should `"tredye_noti"` be added to `SourceType` (preserving `SCHEMA_VERSION="1.0.0"` or bumping minor version), or should `TredyeCandidateAdapter` be gated behind an explicit feature flag?
2. **Demo vs. Live Credential Mode:** Should the `tredye-noti` sidecar run in `--demo` mode during STRATYN CI/dev unless the user explicitly configures Upstox/Tredye credentials in `D:\tredye-noti-audit\.env`?
3. **Dependencies:** Running `D:\tredye-noti-audit` full tests (`engine.test.js`, `fixes.test.js`) requires `npm install` inside `D:\tredye-noti-audit` (`ws`, `express`, `protobufjs`, etc.).

## 3. Planned Tests for H4 Implementation Stage

1. `TredyeDataAdapter` fault-isolation & `STALE_OR_MISSING_DATA` when `127.0.0.1:4600` is offline.
2. Timestamp UTC normalization (`exchange_event_time`, `provider_update_time`, `receive_time`) and market session preservation.
3. `TredyeFlowContextAdapter` separation of microstructure observations from directional signals.
4. `TredyeCandidateAdapter` `CandidateSignal` `None` preservation (`confidence=None`, `expected_return=None`, `evaluation_status="UNVALUATED"`).
5. `TredyeEventAdapter` SSE parsing, correlation IDs, and non-blocking delivery to Rust `/api/v1/notifications/*`.
6. `PAPER_TRADING_ONLY = True` and `RiskExecutionBridge` authority preservation.

## 4. Deliverables Produced

- [H4_TREDYE_REPOSITORY_AUDIT.md](file:///D:/06_MetaRL/reports/phase_h/H4_TREDYE_REPOSITORY_AUDIT.md)
- [H4_TREDYE_MODULE_MAPPING.md](file:///D:/06_MetaRL/reports/phase_h/H4_TREDYE_MODULE_MAPPING.md)
- [H4_TREDYE_API_AND_AUTH.md](file:///D:/06_MetaRL/reports/phase_h/H4_TREDYE_API_AND_AUTH.md)
- [H4_TREDYE_INTEGRATION_ARCHITECTURE.md](file:///D:/06_MetaRL/reports/phase_h/H4_TREDYE_INTEGRATION_ARCHITECTURE.md)
- [H4_TREDYE_FINAL_REPORT.md](file:///D:/06_MetaRL/reports/phase_h/H4_TREDYE_FINAL_REPORT.md)

Awaiting user approval before implementing the H4 integration adapters.

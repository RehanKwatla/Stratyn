# E8 — Next-Generation System Research Blueprint

```
[Market Data Layer (Postgres/TimescaleDB + Parquet)]
        │
        ▼
[Causal Feature & Regime Layer (Python)] ──► [SP-05 Risk Intelligence]
        │                                             │
        ├──► [Quant Candidates: QP-02]                │
        ├──► [ML V2 Candidates: SP-02, SP-03]         │
        └──► [Market Lab Admission Sandbox (23 Swing)]│
                    │                                 │
                    ▼                                 ▼
        [Strategy Selection Layer (Retrained MaskablePPO / Consensus)]
                    │  (Causal State-Dependent Action Mask + NO_TRADE)
                    ▼
        [Deterministic Risk Control Layer (Rust/Python Boundary)]
                    │
                    ▼
        [Execution Simulator / Portfolio & Monitoring Layer]
```
- **Technology Split:** Core backend, API/WebSockets, and deterministic order/risk orchestration in **Rust (Axum + Tokio)**; ML/Quant inference and feature engineering in **Python**; **PostgreSQL + TimescaleDB** for time-series, **Redis** for live state/cache, existing **HTML/CSS/JS** frontend initially.
- **Admission Gate:** Any Market Lab strategy or new specialist must pass C3.2–C3.9 OOS quality, redundancy, and `15 bps` cost gates before entering the selector.

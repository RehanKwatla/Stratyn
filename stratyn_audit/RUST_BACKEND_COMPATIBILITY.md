# STRATYN — RUST BACKEND COMPATIBILITY AUDIT

## 1. Proposed Service Boundary (Axum/Tokio <-> Python Intelligence Services)
STRATYN's Quant (`QP-01..04`), ML V2 (`SP-01..05`), and PPO selector are tightly coupled to **NumPy, Pandas, scikit-learn, PyTorch, and `sb3_contrib`**, so they must remain in Python rather than being ported to Rust.

```
[Rust Core (Axum + Tokio)]
  ├── Auth, Rate Limiting, WebSocket Fanout, OMS/Paper Ledger
  ├── PostgreSQL/TimescaleDB + Redis + Parquet Lake
  └── HTTP/gRPC or Unix-Socket IPC ──► [Python Intelligence Worker(s)]
                                          ├── /v1/infer/hybrid   (Resident ExpertRegistry + MaskablePPO)
                                          ├── /v1/infer/swing    (Market Lab 23 strategies)
                                          ├── /v1/analyze/smc    (Market Lab SMC & TA)
                                          └── /v1/research/note  (Market Lab NSE/Wiki/News)
```

## 2. Technical Readiness Assessment

| Aspect | Status | Findings & Requirements |
|---|---|---|
| **Model Residency** | **PASS (with refactor)** | `ExpertRegistry` (`SP-01..05` + `QP-01..04`) and `MaskablePPO` (`302 KB` zip) can be loaded once at worker startup (`cpu`, ~300–500 MB RAM). |
| **Thread Safety** | **PARTIAL** | `torch` inference (`eval()` + `no_grad()`) is safe for read-only sequential/batched calls, but Python GIL + `pandas`/NumPy allocations + `sklearn` `Ridge`/`LogisticRegression` should run behind **single-process async worker pools or Uvicorn multi-worker processes** (`OMP_NUM_THREADS=1`). |
| **Training Isolation** | **PASS** | `meta_rl/inference/` and `meta_rl/experts/` are cleanly separated from `meta_rl/training/`. |
| **Serialization & Schemas** | **PARTIAL** | `SpecialistOutput` and `RiskSpecialistOutput` (`meta_rl/experts/schemas.py`) are clean `@dataclass` objects with `.to_dict()`, but `HybridSelectorPredictor.predict()` (`predictor.py:13`) currently crashes on import due to missing `meta_rl.data`. NumPy/Pandas types must be cast to native JSON floats/strings before returning to Rust. |
| **Error & Timeout Handling** | **PARTIAL** | Adapters fail closed (`validity=False, ABSTAIN`), but `HybridSelectorPredictor` needs explicit request timeouts, healthcheck (`/healthz` verifying SHA-256 hashes), and graceful worker restart on OOM. |
| **Compute Requirements** | **PASS** | CPU-only (`torch` CPU); no GPU required for inference. |

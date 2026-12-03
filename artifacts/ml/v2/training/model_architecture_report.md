# STRATYN ML V2 — Phase 5.4 Model Architecture Research & Selection Report

**Generated (UTC):** 2026-12-02T21:33:18.060595+00:00  
**Selection Protocol:** Strictly Train (`2008-01-01`–`2022-12-30`) -> Validation (`2023-01-16`–`2024-09-30`). Test & Final Holdout untouched.  
**Parsimony Rule:** Simpler architectures are retained if within `0.005` composite validation score of more complex neural networks.

---

## 1. Architecture Benchmark Summary (Validation Split)

| Specialist | Linear | HistGBM MultiLag | Causal TCN | GRU MultiTask | Causal Transformer | **Selected V2 Architecture** |
|---|---:|---:|---:|---:|---:|---|
| **SP-01** | 0.4062 | 0.3422 | 0.3750 | 0.3954 | 0.3669 | **`linear_baseline`** |
| **SP-02** | 0.2198 | 0.0034 | 0.2472 | 0.3513 | 0.1808 | **`gru_multitask`** |
| **SP-03** | 0.3992 | 0.3177 | 0.3850 | 0.3800 | 0.3958 | **`linear_baseline`** |
| **SP-04** | 0.3196 | 0.1254 | 0.1252 | 0.3238 | 0.1651 | **`linear_baseline`** |
| **SP-05** | 0.9538 | 0.9127 | 0.9957 | 1.0104 | 0.9899 | **`gru_multitask`** |

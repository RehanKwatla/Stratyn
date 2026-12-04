# E9 — Final Research Validation & Decision Gate

| Research Area | Hypothesis | Evidence | Limitations | Decision |
|---|---|---|---|---|
| **Directional Pool (`QP-02`, `SP-02`, `SP-03`)** | Core mean-rev & trend specialists carry OOS signal | Positive `1d sIC` & `L-S` on `test`; `CandA_Unanimous` `+0.260` SR | Majority-vote negative on `test`; `eval_30` survivorship bias | **VALIDATED WITH CONDITIONS** (prune `QP-01/03`, `SP-04`) |
| **`SP-05` Risk Intelligence** | Predicts forward vol & improves risk-adjusted returns | `rv_10 sIC = 0.6860` (5× regime vol), `AUC = 0.8618`; `+0.485` to `+1.462` SR lift | Ensemble still negative on `test` without consensus | **VALIDATED FOR INTEGRATION** (Risk Context + Gate) |
| **C1 State-Dependent Mask** | Eliminates flat `SHORT_NOT_ALLOWED` while preserving exits | `SHORT_NOT_ALLOWED` `-> 0` (`test`), 100% exits preserved | Requires PPO retraining | **VALIDATED WITH CONDITIONS** (apply with retraining) |
| **Confidence-Weighted Sizing** | Uncalibrated confidences improve sizing | ML `<= 0.50`; Quant inverted | Uncalibrated | **NOT SUPPORTED** |
| **Genuine Meta-RL (PEARL/RL²)** | Fast inner-loop adaptation outperforms contextual PPO | Only `30` symbols & `4` regimes | Insufficient task diversity | **REQUIRES FURTHER RESEARCH** (use Contextual/Recurrent PPO first) |
| **Market Lab 23 Swing** | Daily swing strategies expand candidate pool | 23 causal `1d` strategies audited (`D:\market-lab-audit`) | Long-only, no native conf/eret, survivorship bias | **REQUIRES FURTHER RESEARCH** (admission sandbox in Phase F) |

## Proposed Phase F Integration Scope
1. Integrate **Python inference/research service** (`QP-02`, `SP-02`, `SP-03`, `SP-05`, `DeterministicRiskController`) behind the **Rust (Axum/Tokio)** backend & **TimescaleDB/PostgreSQL** store.
2. Expose **C1-masked retraining pipeline** and **Market Lab candidate admission harness** as offline research workflows, without claiming live profitability or enabling live brokerage execution.

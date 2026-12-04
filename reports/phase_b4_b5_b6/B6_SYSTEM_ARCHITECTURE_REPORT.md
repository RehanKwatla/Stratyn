# B6 System Architecture Report

## 1. End-to-End Architecture & State Ownership
```
[Raw/Adjusted OHLCV + Nifty50] ──► [V2 Feature Builder + Scaler] ──► [104-dim Obs]
                                                                          │
[QP-01..04 + SP-01..04 + SP-05] ──────────────────────────────────────────┤
                                                                          ▼
[MaskablePPO (Discrete(9))] ──► [HybridStrategySelectorEnv / Predictor]
                                        │ (symbol, strategy_id, dir, conf, exp_ret, ts)
                                        ▼
                        [DeterministicRiskController + quant_layer RiskController]
                                        │ (RiskDecision: approved, target_weight, action_taken)
                                        ▼ (if approved == True)
                        [DeliveryExecutionEngine (next_open, 15bps, min 100)]
                                        │ (ExecutionResult)
                                        ▼
                        [PortfolioState (cash, shares, realized_pnl, mark @ next2_open)]
```
- **State Ownership:** `PortfolioState` owns cash/shares/entry price/holding bars/peak equity; `DeterministicRiskController` is stateless and authoritative for pre-trade approval; `DeliveryExecutionEngine` is stateless and mutates `PortfolioState` only on approved orders.

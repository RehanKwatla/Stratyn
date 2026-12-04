# G6 — Risk and Execution Integration

- **Implementation:** [risk_execution_bridge.py](file:///D:/06_MetaRL/integration/risk_execution_bridge.py) (`RiskExecutionBridge`, `PAPER_TRADING_ONLY = True`).
- **Boundaries Preserved:**
  - `DeterministicRiskController` + `quant_layer RiskController` remain final authority with unchanged thresholds (`0.95 / 0.06 / 0.12`).
  - `SP-05` `RiskAssessment` can gate new entries (`HIGH` classification -> `SP05_HIGH_RISK_GATE`) and supply volatility context, but **never** blocks `SELL` exits.
  - `DeliveryExecutionEngine` (`next_open`, `15 bps` one-way, `min_trade_notional=100.0`) and `PortfolioState` (portfolio-level ownership) remain untouched; rejected or invalid candidates never mutate `PortfolioState`.
- **Status:** **PASS**

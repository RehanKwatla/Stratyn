# STRATYN — Phase F: Next-Generation Architecture & Training Design

**Workspace:** `D:\06_MetaRL` | **Market Lab Audit Repo:** `D:\market-lab-audit` | **Python:** `3.11.15` | **Git HEAD:** `e80840e07a858e15586670f23fd096555e729b0d` (`main`)

---

## F1 — Next-Generation 10-Layer System Architecture

### 1. Logical Architecture Diagram
```
[Upstream Primary Provider: Market Lab] ──► (Historical OHLCV, Live Quotes, Indices, Sector,
  (or Future Licensed Provider)               Smart Money, Research Notes, 23 Swing Strategies)
        │  (Pluggable Ports: HistoricalMarketDataPort | LiveMarketDataPort | ResearchAndStrategyPort)
        ▼
[Layer 1: STRATYN Market Data Ingestion, Validation & Storage Layer]
  (Schema/OHLCV validation, freshness TTL, symbol/IST->UTC normalization, TimescaleDB + Parquet + Redis)
  (Offline-reproducible snapshots: training/eval work even when Market Lab is offline; fail-closed on stale/invalid)
        │
        ▼
[Layer 2: Market Context & Causal Feature Engine] (Python)
        │  (28 context features, causal regime_mkt_dir / regime_vol, sector RS)
        ├──────────────────────────┬──────────────────────────┬──────────────────────────┐
        ▼                          ▼                          ▼                          ▼
[Layer 3: Quant Engine]    [Layer 4: ML Engine]    [Layer 5: Market Lab]      [Layer 6: Risk Intel]
(QP-02 retained;           (SP-02, SP-03 retained; (23 swing candidates,      (SP-05: rv_10 sIC 0.686,
 QP-04 restricted;          SP-01 investigate;      isolated via adapter)      high_vol AUC 0.862;
 QP-01/03 excluded)         SP-04 excluded)                                    non-directional only)
        │                          │                          │                          │
        └──────────────────────────┴──────────────────────────┴──────────────────────────┤
                                                                                         ▼
                                            [Layer 7: Strategy Intelligence & Selection Engine]
                                            (Horizon-grouped, C1 causal mask, consensus/PPO, NO_TRADE)
                                                                                         │
                                                                                         ▼
                                            [Layer 8: Deterministic Risk Control (Final Authority)]
                                            (DeterministicRiskController + quant_layer RiskController)
                                                                                         │ (approved only)
                                                                                         ▼
                                            [Layer 9: Execution & Portfolio Engine]
                                            (DeliveryExecutionEngine, PortfolioState, Vol-Target Sizing)
                                                                                         │
                                                                                         ▼
                                            [Layer 10: Monitoring, Calibration & Evaluation]
                                            (Drift, ECE, Sharpe/DD, Audit Logs, Model Registry)
```

### 2. Layer 1 Provider Abstraction & Resilience Contract
- **Primary Provider & Swappability:** Market Lab is STRATYN's primary upstream provider, accessed strictly through three decoupled ports (`HistoricalMarketDataPort`, `LiveMarketDataPort`, `ResearchAndStrategyPort`) so a future licensed/alternative provider can replace Market Lab without rewriting Quant, ML, or selection engines.
- **STRATYN Ownership:** STRATYN owns ingestion, schema/OHLCV validation, corporate-action checks, canonical symbol normalization (`RELIANCE` ↔ `RELIANCE.NS`), NSE session IST→UTC timestamp alignment, and local persistence (`TimescaleDB`/`PostgreSQL` + `Parquet` + `Redis`).
- **Offline Reproducibility & Fail-Closed Guards:** Historical training and evaluation read immutable local snapshots (fully reproducible when Market Lab is offline). Live outages, stale feeds, or missing/invalid fields fail closed to `STALE_OR_MISSING_DATA` / `NO_TRADE` and never propagate silently into trading decisions. Data licensing boundaries are enforced per feed.

### 3. Layer Status Separation
- **Existing Validated:** `DeterministicRiskController`, `quant_layer RiskController`, `DeliveryExecutionEngine`, `PortfolioState`, `SP-05`, `QP-02`, `SP-02`, `SP-03`, `HybridSelectorPredictor` (`B1`/`B2`/`B4` repaired).
- **Proposed New / Modified:** Common Candidate Ecosystem (`F2`), Horizon-Aware Selection Engine (`F3`), C1 Causal Feasibility Mask + Retrained Selector (`F4`), Market Lab Candidate Adapter (`F7`), Rust Axum/Tokio API Gateway (`F8`).
- **Research-Only / Excluded:** `QP-01`, `QP-03`, `SP-04` (retained in repo, excluded from next training pool); `CandA_Unanimous` (`+0.60%` / `SR=+0.260` on `test`, statistically uncertain).

---

## F2 — Strategy Candidate Ecosystem

### 1. Common Candidate Schema (`CandidateSignal`)
To unify Quant (`meta_rl/experts/schemas.py`), ML V2, and Market Lab (`D:\market-lab-audit\lab\swing.py`) without inventing missing fields:
- **Required:** `candidate_id`, `source_type` (`"quant" | "ml_v2" | "market_lab"`), `strategy_id`, `model_version`, `symbol`, `signal_timestamp` (UTC), `data_timestamp` (UTC), `direction` (`+1 | -1 | 0`), `prediction_horizon` (`1d | 5d | 10d | 20d | exit_driven`), `validity` (`bool`), `provenance`.
- **Strictly Optional (`None` when unsupported — NEVER silently `0.0`):** `signal_strength`, `expected_return`, `confidence`, `uncertainty`, `holding_period`, `stop_price`, `required_features`, `evaluation_status`.

### 2. Candidate Admission Lifecycle
`Discovered` → `Registered` → `Validated (schema/causality)` → `Backtested (15 bps, purge/embargo)` → `Evaluated (C3.2–C3.9 gates: sIC > 0, L-S > 0, non-redundant)` → `Approved for Research` → `Eligible for Selection` → `Monitored` → `Suspended/Retired`.

---

## F3 — Strategy Intelligence & Selection Engine Design

### 1. 13-Stage Decision Pipeline
1. Receive candidates → 2. Validate `data_timestamp` freshness → 3. Filter `validity == True` → 4. Filter `evaluation_status == ELIGIBLE` → 5. Group by compatible horizon (`1d` vs `5d` vs `10d/20d` vs `exit_driven`; never equate `1d` and `20d` returns without explicit horizon scaling) → 6. Evaluate directional agreement → 7. Detect conflicts → 8. Attach causal `regime_mkt_dir` / `regime_vol` → 9. Attach `SP-05` risk context (`volatility_forecast`, `high_vol_prob`, `trade_suitability`) → 10. Rank/score opportunities (or run retrained selector) → 11. Apply explicit `NO_TRADE` criteria → 12. Emit proposed order → 13. Submit to `DeterministicRiskController`.

### 2. Conflict & Edge-Case Rules
- **`QP-02` vs `SP-02` disagree:** If flat, default to `NO_TRADE` unless consensus/selector overrides; **if holding long**, any valid `SELL` (`-1`) from an eligible specialist preserves exit capability (portfolio-level ownership).
- **3 strategies agree but `SP-05` flags high risk (`high_vol_prob > 0.5` or `trade_suitability < 0.5`):** Suppress new entry (`NO_TRADE`) or scale down risk budget; never block a `SELL` exit.
- **Stale / unavailable / all-invalid:** Fail closed to `NO_TRADE`.

---

## F4 — Next-Generation Meta-RL & Learning Architecture

1. **Baseline 1 — Contextual PPO (Current):** Retrain `MaskablePPO` on pruned pool (`QP-02`, `SP-02`, `SP-03`, `NO_TRADE` = `Discrete(4)`, or `Discrete(5)` if `SP-01` passes investigation) with **C1 causal state-dependent masking** (`SHORT_NOT_ALLOWED` reduced to `0`) and `SP-05` risk context.
2. **Candidate 2 — Recurrent PPO (LSTM/GRU):** Tracks multi-bar specialist hit-rate and regime transitions across `seq_len = 20..60`, resetting hidden state strictly at episode/split boundaries. Recommended next ML-selector upgrade over MLP.
3. **Candidate 3 — Context-Conditioned Policy:** Conditions on `SP-05` risk forecasts, causal market regimes, and Market Lab sector relative strength.
4. **Candidate 4 — Genuine Meta-RL (PEARL / RL²):** Deferred to future research (`E3`) until task diversity expands beyond `30` symbols (`train_pool_300` -> `unseen_100`, causal `K=20` support -> `Q=60` query, proving unseen-task adaptation over Recurrent PPO).
5. **Required Baselines:** Every learned selector must beat `NO_TRADE` (Cash), `NIFTY 50 B&H`, `CandA_Unanimous` (`+0.60%`, `SR=0.260` on `test`), and `CandE` (`SP-05`-gated consensus).

---

## F5 — Training Data & Model Development Pipeline

- **Strict Dataset Separation:** Separate (a) Directional Specialist panel (`v2_panel_master.parquet`), (b) `SP-05` risk targets, (c) OOF Selector experience (`purge=21`, `embargo=10`), and (d) Portfolio evaluation.
- **Fresh Holdout Requirement:** Because `2025-10-21..2026-10-23` (`final_holdout`) was already exposed in `final_test_evaluation.json`, **a new untouched post-`2026-10-23` evaluation window is mandatory** before any final generalization claim; additionally, historical universe expansion must address `ended_before_2026_01_count = 0` survivorship bias.
- **Registry & Reproducibility:** Every run logs Git SHA, dataset SHA-256, feature/label versions, hyperparameters, seed, split dates, calibration ECE, and artifact hashes across `Research → Candidate → Validated → Approved → Deployed → Retired`.

---

## F6 — Risk Intelligence & Portfolio Architecture

- **`SP-05` (Intelligence) vs `DeterministicRiskController` (Authority):** `SP-05` (`rv_10 sIC = 0.6860`, `AUC = 0.8618`) informs sizing and entry gating (`CandE` cut `test` max DD from `-8.69%` to `-5.38%`), while `DeterministicRiskController` + `quant_layer RiskController` retain non-bypassable hard authority over position caps, drawdowns, daily loss, cash reserve, sector/correlation limits, and long-only enforcement.
- **Position Sizing:** Replace uncalibrated confidence sizing (ML `<= 0.50`, Quant inverted) with `SP-05` volatility-targeted sizing: `target_w = min(max_position_weight, target_vol / max(sp05_vol, eps))`.
- **Explicit `NO_TRADE` Reasons:** `NO_VALID_CANDIDATE`, `INCOMPATIBLE_HORIZON`, `INSUFFICIENT_CONSENSUS`, `HIGH_SP05_RISK`, `MARKET_STRESS_HALT`, `STALE_OR_MISSING_DATA`, `RISK_LIMIT_BREACH`.

---

## F7 — Market Lab Strategy & Information Architecture

Audited `D:\market-lab-audit` (`app.py`, `lab/swing.py`, `lab/industries.py`, `lab/research.py`, `sm/`, `web/`):

| Market Lab Module | Contents | Classification |
|---|---|---|
| **Swing Lab** (`lab/swing.py`, `swing_live.py`) | 23 daily `1d` long-only swing strategies (`20` trend/breakout, `3` MR: `s_rsi2`, `s_3down`, `s_bb_low`) | **Candidate Strategy Signals** (admit individually via F2 gates) |
| **Smart Money** (`sm/structure.py`, `sm/smc.py`, `/api/sm/*`) | BOS, CHoCH, swings (`HH/HL/LH/LL`), order blocks, FVG, liquidity sweeps | **Market Context Features** (audit causality of `swings(n=3)` before ML use) |
| **Sector Map** (`lab/industries.py`, `/api/sector`) | Sector relative strength, rotation, stock-to-sector mapping | **Market Context Feature & Risk Sector Map** (feeds `quant_layer` `sector_map`) |
| **Research Notes** (`lab/research.py`, `/api/research`) | Company description, quarterly results, valuation, peers | **Fundamental Context (Slow-moving / UI only)** — not short-term alpha |
| **Charts** (`/api/chart`, `web/`) | Historical OHLCV, overlays, stop/target visualization | **Visualization Only** (avoid duplicating STRATYN feature engine) |

---

## F8 — Backend, Service & Communication Architecture

- **Core Backend (`Rust` + `Axum` + `Tokio`):** Owns API gateway (`REST` + `WebSocket`), request validation, state orchestration, deterministic risk-gate enforcement, and authentication.
- **Intelligence Service (`Python`):** Runs `QP-02`, `SP-02`, `SP-03`, `SP-05`, Market Lab `swing_live`, feature engineering (optimizing the `~28s` `_compute_causal_trail_rets` slow path via caching/precomputation), and offline training/backtesting. Do **not** rewrite Python ML/Quant in Rust.
- **Upstream Data Ingestion Boundary:** Decoupled from Market Lab's dashboard runtime (`D:\market-lab-audit\app.py`). Separate ingestion workers/adapters consume `HistoricalMarketDataPort`, `LiveMarketDataPort`, and `ResearchAndStrategyPort` with explicit timeouts, retries, freshness TTLs, and schema validation before writing to TimescaleDB/Redis.
- **Storage:** **PostgreSQL + TimescaleDB** (OHLCV, signals, risk decisions, portfolio ledger), **Redis** (live quotes, cached features/state), **Parquet** (offline reproducible research/OOF snapshots).
- **Frontend:** Reuse `D:\market-lab-audit\web\` vanilla HTML/CSS/JS initially; no React rewrite required.

---

## F9 — Authoritative Blueprint Summary & F10 — Phase G Integration Handoff

### Phase G Work Packages (Integration Readiness)
- **G1 (Market Lab Audit):** Verify all 23 `lab/swing.py` strategies, `sm/structure.py` causality, and data/licensing boundaries.
- **G2 (Candidate Contract):** Implement `CandidateSignal` Pydantic/dataclass schema with explicit `None` for missing metadata.
- **G3 (STRATYN Adapters):** Wrap `QP-02`, `SP-02`, `SP-03`, `SP-05`, `DeterministicRiskController`, and `PortfolioState` behind versioned service interfaces; vectorize/cache `causal_trail_ret_20`.
- **G4 (Market Lab Adapters):** Build `SwingCandidateAdapter` (`lab/swing_live.py`), `SectorMapAdapter` (`lab/industries.py`), and `SmartMoneyContextAdapter`.
- **G5 (Data Integration):** Implement pluggable `HistoricalMarketDataPort` / `LiveMarketDataPort` / `ResearchAndStrategyPort` with Market Lab as primary provider, symbol normalization (`RELIANCE` vs `RELIANCE.NS`), IST/UTC session alignment, corporate-action/licensing metadata, TimescaleDB/Parquet offline snapshots, and fail-closed stale-feed guards.
- **G6 (Risk & Execution):** Wire `sector_map` into `quant_layer RiskController` and preserve fail-closed `ExecutionResult`.
- **G7 (Integration Tests):** Contract, stale-data, missing-data, fault-isolation, deterministic-replay, and `< 2s` latency tests.
- **G8 (Acceptance Gate):** Zero protected-hash drift, `100%` contract test pass, explicit paper-trading-only flag (no live brokerage execution).

---

## Artifact Integrity & Regression Health
- All 6 protected model, config, scaler, raw CSV, and Parquet SHA-256 hashes verified unchanged (`C98F83...`, `D5B44A...`, `B8CA28...`, `DAF825...`, `868B36...`, `11E980...`).
- Existing Phase D/C regression suites remain healthy (`164` tests verified in Phase D; zero production code modified in Phase F).

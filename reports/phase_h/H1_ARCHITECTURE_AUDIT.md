# H1 — Architecture Audit

**Workspace:** `D:\06_MetaRL` (`main`, `e80840e`) | **Market Lab:** `D:\market-lab-audit` | **Python:** `3.11.15` (`.venv311`)

## 1. Existing, Reusable, and Missing Components

| Component | Current Location | Status | Reusability / Gap |
|---|---|---|---|
| **Quant Specialists (`QP-01..04`)** | `quant_layer/models/quant_engine/` | **Verified & Healthy** (`72` tests) | Reusable as-is via `QuantCandidateAdapter` (`QP-02` eligible) |
| **ML V2 (`SP-01..04`, `SP-05`)** | `trained_agents_v2/` | **Verified & Healthy** (`8` tests) | Reusable as-is via `MLCandidateAdapter` & `RiskIntelligenceAdapter` |
| **PPO Selector (`Discrete(9)`)** | `meta_rl/` | **Verified & Frozen** | Reusable for diagnostics/replay; protected from retraining |
| **Risk & Execution (`DeterministicRiskController`, `DeliveryExecutionEngine`, `PortfolioState`)** | `meta_rl/environment/` | **Verified & Repaired** | Reusable behind `RiskExecutionBridge` (`PAPER_TRADING_ONLY = True`) |
| **Phase G Integration Layer** | `integration/` (`candidate_contract.py`, `market_data.py`, `stratyn_adapters.py`, `market_lab_adapters.py`, `risk_execution_bridge.py`) | **Verified** (`16` tests, `p99 = 703.61ms`) | Reusable Python intelligence/adapter core |
| **Market Lab Dashboard & 23 Swing** | `D:\market-lab-audit\` (`app.py`, `lab/`, `sm/`, `web/`) | **Existing** | Reusable upstream provider + `web/` vanilla HTML/JS (`index.html`, `lab.html`, `sector.html`, `smart.html`) |
| **Rust Axum/Tokio Backend** | None (`rustc`/`cargo` not installed) | **Missing** | Must be initialized in H2 (`rustup` + `backend/` Cargo workspace) |
| **PostgreSQL + TimescaleDB + Redis** | None (`docker` installed; `psql`/`redis-server` not local) | **Missing** | Must be provisioned via `docker-compose.yml` in H2 |
| **Event System & Tredy Noti** | None in `D:\06_MetaRL` or `D:\market-lab-audit` | **Missing / Uninspected** | Tredy Noti API spec/credentials not present; must not be invented |

## 2. Frontend Evaluation (`D:\market-lab-audit\web\`)
`D:\market-lab-audit\web\` contains 4 self-contained vanilla HTML/CSS/JS pages (`index.html` 3 KB, `lab.html` 25 KB, `sector.html` 103 KB, `smart.html` 83 KB). **Decision:** Extend this vanilla HTML/CSS/JS frontend (adding a STRATYN Intelligence/Risk/Portfolio view served by Axum) rather than rewriting in React/Next.js, avoiding unnecessary build complexity.

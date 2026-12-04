# STRATYN — INTEGRATION READINESS & SEQUENCING

## 1. Mandatory Prerequisites Before Integration

1. **Restore `meta_rl/data/` & Fix `.gitignore` (`Critical`):** Fix `data/` -> `/Data/` & `/data/` in `.gitignore` so `meta_rl/data/` is tracked, unblocking `trading_env.py`, `predictor.py`, and `test_meta_rl_suite.py`.
2. **Replace Corrupted `Data/Raw/indian-market-historical-ohlcv.csv` (`Critical`):** Current `941.7 MB` file on disk is `0xFF`-filled. Restore authentic CSV (`sha256: 868b36e4...`) or migrate historical research storage to clean **Parquet**.
3. **Remove Committed `.venv/` & Standardize Environment (`High`):** Untrack `.venv/` and recreate a clean environment from pinned `requirements.txt` (including `pyarrow`).
4. **Fix `HybridSelectorPredictor` Skew & `RiskConfig` Mismatch (`Critical`):** Compute real `causal_trail_ret_20` in `predictor.py`, align `RiskConfig` (`0.80/0.05/0.10` vs `0.95/0.06/0.12`), and pass real `StrategySignal` metadata to `quant_layer` `RiskController`.
5. **Resolve PPO Mode Collapse & Survivorship Bias (`Critical` for Trading):** Do **not** enable automated or paper trading with the current `-0.690` Test Sharpe PPO checkpoint. Re-evaluate on a survivorship-free universe with `SELL`-when-flat masking and multi-regime validation.

## 2. Recommended Integration Sequence

1. **Phase A — STRATYN Stabilization (Python):** Fix `.gitignore`, restore `meta_rl/data/`, fix `predictor.py` & `RiskConfig`, and verify `test_meta_rl_suite.py` (`7/7`), `test_v2_suite.py` (`8/8`), and `quant_layer` tests (`71/72`).
2. **Phase B — Shared Data Foundation:** Migrate Market Lab `.pkl` bars and STRATYN `.parquet` panels into a unified **Parquet** historical store + **PostgreSQL/TimescaleDB** + **Redis** schema.
3. **Phase C — Python Intelligence Microservices:** Wrap `QP-01..04`, `SP-01..05`, `HybridSelectorPredictor`, Market Lab `swing.py` (23 strategies), `smc.py`, and `research.py` behind stateless JSON endpoints.
4. **Phase D — Rust Core (Axum + Tokio):** Build API gateway, WebSocket fanout, auth, and paper-trading OMS/ledger with deterministic `RiskController` enforcement.
5. **Phase E — Customized Market Lab Frontend:** Replace `index.html` Shadow-DOM + polling with modular routing + WebSockets, and add STRATYN Specialist/Risk/Portfolio panels.

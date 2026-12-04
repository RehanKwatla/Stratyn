# STRATYN — Phase C2: Evaluation Integrity, Out-of-Sample Generalization & Market Robustness Report

**Workspace:** `D:\06_MetaRL` | **Python:** `D:\06_MetaRL\.venv311\Scripts\python.exe` (`3.11.15`) | **Git HEAD:** `e80840e07a858e15586670f23fd096555e729b0d` (`main`)

---

## C2.1 — Evaluation Data Governance & Holdout Exposure

Verified `Data/meta_rl/hybrid_experience_eval30.parquet` (`65,120` rows, `30` symbols) and `artifacts/ml/v2/data_audit/chronological_split_manifest.json` (`purge_bars=21`, `embargo_bars=10`, `max_horizon_bars=20`, `execution_entry_lag=1`). Note that the Parquet file contains both `split` (V2 panel split) and `meta_split` (Meta-RL split):

| Dataset | Split (`meta_split` / `split`) | Date Range (`meta_split`) | Rows (`meta_split` / `split`) | Historical Usage | Permitted Future Use | Leakage / Exposure Status |
|---|---|---|---|---|---|---|
| `hybrid_experience_eval30.parquet` | `train` | `2018-02-15..2022-12-30` | `36,150` / `36,450` | PPO training & OOF generation | Training only | None (strictly `< val_min`) |
| `hybrid_experience_eval30.parquet` | `val` | `2023-01-16..2024-09-30` | `12,570` / `11,070` | Early stopping, HP & seed `777` selection | Validation / HP selection | None (strictly `< test_min`) |
| `hybrid_experience_eval30.parquet` | `test` | `2024-10-15..2025-10-06` | `7,290` / `5,790` | Repeatedly evaluated (B3, B6, C1, C2) | Diagnostic OOS benchmark | Repeatedly inspected |
| `hybrid_experience_eval30.parquet` | `final_holdout` | `2025-10-21..2026-10-23` | `7,310` / `5,810` | **ALREADY EXPOSED** in `final_test_evaluation.json` (`multiseed_final_holdout_previously_exposed`) | Exposed historical eval only | **NOT a pristine holdout** |
| `hybrid_experience_eval30.parquet` | `excluded_embargo` / `excluded_boundary` | `2018-01-01..2026-10-23` | `1,800` / `6,000` | Excluded purge/embargo buffers | Never use in train/eval | Enforces split isolation |

---

## C2.2 — Survivorship Bias & Historical Universe Audit

Inspected `artifacts/ml/v2/data_audit/universe_manifest.json` and `Data/Raw/indian-market-historical-ohlcv.csv` (`7,967,459` rows, `2,704` symbols in raw CSV; `2,654` stock symbols in manifest):
- `eligible_800_symbols_count = 1,895`, `active_through_2026_10_count = 2,632`, **`ended_before_2026_01_count = 0`**.
- **Missing Data:** Authoritative historical delisting, merger, suspension, and ticker-rename status records are **not available** in the dataset.
- **Survivorship Impact:** Because zero symbols ended trading before `2026-01-01`, companies that delisted, merged, or went bankrupt between 1991 and 2025 are absent. Both `stratified_eval_30` and `v1_unseen_cohort_100` are survivorship-conditioned, which biases historical return/survival estimates upward. Point-in-time constituent & delisting-return data would be required to eliminate this bias.

---

## C2.3 — Unseen Symbol Generalization

Verified symbol cohorts from `universe_manifest.json` and `v2_panel_master.parquet` (`400` symbols):
- `eval30` (`30` symbols): `30/30` in `panel400`, `21/30` in `liq900`, `2/30` overlap with `unseen100` (`100/100` in `panel400`).
- **ML V2 Cross-Symbol Generalization (`artifacts/ml/v2/evaluation/cross_symbol_validation.json`, `unseen_100_test`, `n = 19,298`):**
  - `SP-01`: `pearson_ic = 0.0461`, `spearman_ic = 0.0585`, `dir_acc = 57.95%`, `roc_auc = 0.5368`, `ece = 0.10226`
  - `SP-02`: `pearson_ic = 0.0432`, `spearman_ic = 0.0353`, `dir_acc = 51.73%`, `roc_auc = 0.5439`, `ece = 0.05393`
  - `SP-03`: `pearson_ic = 0.0715`, `spearman_ic = 0.1031`, `dir_acc = 58.61%`, `roc_auc = 0.5162`, `ece = 0.15040`
  - `SP-04`: `pearson_ic = 0.0434`, `spearman_ic = 0.0415`, `dir_acc = 49.60%`, `roc_auc = 0.5506`, `ece = 0.07802`
  - `SP-05` (risk-only): `pearson_ic = 0.1932`, `spearman_ic = 0.1641`, `roc_auc = 0.5650`, `ece = 0.07457`
- **PPO Unseen-Symbol Limitation:** PPO was trained and evaluated solely on `eval_30` (`hybrid_experience_eval30.parquet`); unseen-symbol PPO generalization across `unseen_100` is **not supported by an existing PPO experience panel** (marked **INCONCLUSIVE** for PPO).

---

## C2.4 — Market Regime Robustness

Inspected `trained_agents_v2/common/features.py:333-345`:
- `regime_mkt_dir` (`Bullish`, `Bearish`, `Sideways`, `Transition`) uses `bench_ret_20`, `bench_ret_60`, `bench_ema20`, `bench_ema50`.
- `regime_vol` (`Low` `< 0.33`, `Medium`, `High` `> 0.67`) uses `bench_rv20_pctile_252`.
- Confirmed **strictly causal** via future-perturbation test in `test_c2_evaluation_integrity.py`.

**Per-Regime Test Split Performance (`artifacts/meta_rl/evaluation/final_test_evaluation.json`, Original Frozen Env):**

| Regime (`n_days`) | Seed 42 (`net_ret` / `Sharpe`) | Seed 123 (`net_ret` / `Sharpe`) | Seed 777 (`net_ret` / `Sharpe`) |
|---|---|---|---|
| `mkt:Bearish` (`48`) | `-0.00574` / `-3.804` | `-0.00223` / `-1.872` | `-0.00362` / `-2.452` |
| `mkt:Bullish` (`32` — small sample) | `-0.00396` / `-0.811` | `-0.00600` / `-1.193` | `-0.01356` / `-2.612` |
| `mkt:Sideways` (`64`) | `-0.01028` / `-2.074` | `+0.00267` / `+0.891` | `+0.00236` / `+0.437` |
| `mkt:Transition` (`97`) | `-0.02345` / `-1.295` | `-0.00078` / `-0.052` | `-0.00313` / `-0.256` |
| `vol:High` (`79`) | `+0.01782` / `+1.882` | `+0.00999` / `+1.152` | `+0.00190` / `+0.200` |
| `vol:Low` (`91`) | `-0.02136` / `-2.543` | `+0.00654` / `+1.377` | `-0.00584` / `-0.618` |
| `vol:Medium` (`71`) | `-0.03908` / `-2.986` | `-0.02256` / `-2.611` | `-0.01399` / `-2.489` |

---

## C2.5 — Multi-Seed Policy Stability (`test` split, `n = 241` days, Original Frozen Env)

| Metric | Seed 42 | Seed 123 | Seed 777 (Frozen Final) | Dispersion (Mean / Std / Min..Max) |
|---|---|---|---|---|
| Net Return | `-0.04285` | `-0.00634` | `-0.01789` | `-0.02236` / `0.01866` / `-0.04285..-0.00634` |
| CAGR | `-0.04476` | `-0.00663` | `-0.01870` | `-0.02336` / `0.01949` / `-0.04476..-0.00663` |
| Sharpe Ratio | `-1.321` | `-0.258` | `-0.690` | `-0.756` / `0.534` / `-1.321..-0.258` |
| Sortino Ratio | `-1.002` | `-0.191` | `-0.656` | `-0.616` / `0.407` / `-1.002..-0.191` |
| Max Drawdown | `-0.04777` | `-0.02731` | `-0.02774` | `-0.03427` / `0.01169` / `-0.04777..-0.02731` |
| Calmar Ratio | `-0.937` | `-0.243` | `-0.674` | `-0.618` / `0.350` / `-0.937..-0.243` |
| Trades / Turnover | `759` / `0.03481` | `524` / `0.02645` | `391` / `0.02240` | `558` / `186` / `391..759` |
| Win Rate / Profit Factor | `31.54%` / `0.679` | `41.08%` / `0.927` | `34.85%` / `0.852` | `35.82%` / `0.819` |
| Avg Win / Avg Loss | `+0.00120` / `-0.00155` | `+0.00078` / `-0.00104` | `+0.00121` / `-0.00123` | - |
| Total Cost / Avg Exposure | `36,652.87` / `10.77%` | `28,456.13` / `6.78%` | `24,170.85` / `9.77%` | - |
| Entropy (bits) / Rejection % | `1.3936` / `59.2%` | `1.6635` / `56.7%` | `1.4762` / `42.4%` | *(C1 diagnostic mask reported separately in C1)* |

---

## C2.6 — Execution Cost Sensitivity (Seed 777 Frozen Final, `test` split)

| One-Way Cost | Net Return | Sharpe | Max Drawdown | Trades | Avg Turnover | Cost Paid | Cost % of `|Gross|` |
|---|---|---|---|---|---|---|---|
| `0.0 bps` (Gross) | `-0.00939` | `-0.355` | `-0.02563` | `391` | `0.02239` | `0.00` | `0.0%` |
| `5.0 bps` | `-0.01206` | `-0.460` | `-0.02625` | `391` | `0.02239` | `8,074.51` | `28.5%` |
| `10.0 bps` | `-0.01476` | `-0.566` | `-0.02700` | `393` | `0.02249` | `16,199.36` | `57.2%` |
| `15.0 bps` (Baseline) | `-0.01789` | `-0.690` | `-0.02774` | `391` | `0.02240` | `24,170.85` | `90.5%` |
| `20.0 bps` | `-0.02061` | `-0.802` | `-0.02982` | `384` | `0.02207` | `31,764.79` | `119.5%` |
| `30.0 bps` | `-0.02417` | `-0.948` | `-0.03297` | `378` | `0.02180` | `47,001.85` | `157.4%` |
| `50.0 bps` | `-0.03415` | `-1.353` | `-0.04075` | `358` | `0.02088` | `74,907.95` | `263.8%` |

**Break-even cost:** **None** — the frozen policy is already gross-negative (`-0.00939`) at `0.0 bps`.

---

## C2.7 — Benchmark Comparison (`2024-10-15..2025-10-01`, `n = 241` days)

| Strategy / Benchmark | Net Return | CAGR | Sharpe | Max Drawdown | Avg Exposure | Notes |
|---|---|---|---|---|---|---|
| Cash (0% exposure) | `0.00000` | `0.00000` | `0.000` | `0.00000` | `0.00%` | Risk-free baseline |
| `NIFTY 50` Buy & Hold | `-0.00882` | `-0.00922` | `-0.008` | `-0.11872` | `100.00%` | Causal index benchmark |
| EW `Eval30` Buy & Hold | `-0.00888` | `-0.00928` | `+0.057` | `-0.19353` | `100.00%` | Survivorship-conditioned |
| PPO Seed 777 (Frozen Final) | `-0.01789` | `-0.01870` | `-0.690` | `-0.02774` | `9.77%` | Low exposure & DD, negative net return |

---

## C2.8 — Statistical Significance & C2.9 — Tail Risk (`test` split, `n = 241`)

| Seed | Skewness | Kurtosis | Lag-1 AC | Block-Bootstrap Sharpe 95% CI (`block=5, B=1000`) | `P(SR > 0)` | Worst 1d | Worst 5d | `CVaR 5%` | Max DD Duration |
|---|---|---|---|---|---|---|---|---|---|
| `42` | `-5.311` | `54.249` | `-0.002` | `[-3.094, 0.908]` | `0.108` | `-2.28%` | `-2.51%` | `-0.60%` | `240d` |
| `123` | `-4.822` | `48.262` | `-0.206` | `[-1.624, 1.904]` | `0.403` | `-1.56%` | `-1.43%` | `-0.41%` | `240d` |
| `777` | `-2.026` | `16.276` | `-0.118` | `[-2.287, 1.530]` | `0.284` | `-1.08%` | `-1.12%` | `-0.45%` | `240d` |

- **Statistical Conclusion:** All 95% Sharpe CIs span zero, returns exhibit severe negative skew and fat tails, and all point estimates are negative. RiskController successfully capped `max_dd` (`-2.73%` to `-4.78%` vs. `-11.87%` NIFTY 50) via `MARKET_STRESS_HALT` and `max_drawdown_circuit_breaker`.

---

## C2.10 — Frozen Evaluation Protocol, Tests & Protected Artifact Integrity

- **Frozen Protocol:** `meta_split` (`train: 2018-02-15..2022-12-30`, `val: 2023-01-16..2024-09-30`, `test: 2024-10-15..2025-10-06`), `15 bps` one-way cost, `next_open` fill, `next2_open` mark, causal `regime_mkt_dir`/`regime_vol`, `NIFTY 50` benchmark, block-bootstrap (`block=5`). Note that a fresh, unexposed post-`2026-10-23` window would be required for a true pristine holdout.
- **Tests Executed:** `meta_rl/tests/test_c2_evaluation_integrity.py` + all 8 prior suites (`9` suites total): **`83 passed in 55.16s`** (`0` failed, `0` skipped, `0` warnings).
- **Protected Hashes:** All 6 protected model, config, scaler, raw CSV, and Parquet SHA-256 hashes verified unchanged (`C98F83...`, `D5B44A...`, `B8CA28...`, `DAF825...`, `868B36...`, `11E980...`).

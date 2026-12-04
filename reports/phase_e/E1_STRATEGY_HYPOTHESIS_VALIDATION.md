# E1 — Trading Strategy Hypothesis Validation

Evaluated on `Data/meta_rl/hybrid_experience_eval30.parquet` across `meta_split="val"` (`2023-01-16..2024-09-30`, `n = 12,570`) and `meta_split="test"` (`2024-10-15..2025-10-06`, `n = 7,290`), respecting causal next-open execution (`exec_ret_1d`) and native specialist horizons:

| Family | Specialists | `val` (`1d sIC` / `L-S`) | `test` (`1d sIC` / `L-S` / Native `sIC`) | Hypothesis Verdict |
|---|---|---|---|---|
| **Momentum** | `QP-01`, `SP-01` | `QP-01`: `-0.0213` / `-0.00081`<br>`SP-01`: `+0.0225` / `-0.00034` | `QP-01`: `-0.0444` / `-0.00198`<br>`SP-01`: `+0.0216` / `+0.00042` / 10d `-0.0114` | `QP-01` **CONTRADICTED**; `SP-01` **INCONCLUSIVE** |
| **Mean Reversion** | `QP-02`, `SP-02` | `QP-02`: `+0.0218` / `+0.00077`<br>`SP-02`: `+0.0141` / `-0.00128` | `QP-02`: `+0.0366` / `+0.00184`<br>`SP-02`: `+0.0300` / `+0.00157` / 5d `+0.0360` | **SUPPORTED (Predictive)**; net standalone negative after `15 bps` |
| **Trend Following** | `QP-03`, `SP-03` | `QP-03`: `-0.0099` / `-0.00076`<br>`SP-03`: `+0.0083` / `-0.00032` | `QP-03`: `-0.0364` / `-0.00192`<br>`SP-03`: `+0.0191` / `+0.00114` / 20d `+0.0230` | `QP-03` **CONTRADICTED**; `SP-03` **SUPPORTED (Predictive)** |
| **Breakout** | `QP-04`, `SP-04` | `QP-04`: `-0.0210` / `-0.00404`<br>`SP-04`: `-0.0117` / `-0.00110` | `QP-04`: `-0.0195` / `-0.00075`<br>`SP-04`: `+0.0123` / `-0.00049` / 10d `-0.0299` | **CONTRADICTED** (low sample / negative native IC) |
| **Conservative Risk** | `SP-05` | Evaluated in C2/C3 | `rv_10 sIC = +0.6860`, `high_vol AUC = 0.8618` | **STRONGLY SUPPORTED** (Risk-Only) |

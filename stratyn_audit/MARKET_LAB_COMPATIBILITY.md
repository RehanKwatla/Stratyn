# STRATYN — MARKET LAB COMPATIBILITY AUDIT

**Reference Audit:** `D:\market-lab-audit\audit\` (`ba3f771802010285f248ab634fc5044daf1974ac`).

## 1. Feature & Schema Compatibility

| STRATYN Component | Required Inputs | Can Market Lab Data Satisfy Directly? | Required Transformations / Gaps |
|---|---|---|---|
| **ML V2 (`SP-01..05`)** | `>= 310` daily bars of **adjusted** OHLCV + NIFTY 50 benchmark (`adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_volume`, `date`). | **PARTIAL.** Market Lab `lab/bars.py` downloads Yahoo `1d` (`5y`) into `data/bars/1d/{SYM}.pkl`. | 1) Convert `.pkl` to **Parquet**. 2) Yahoo `chart` `1d` returns raw/split-adjusted OHLC + `adjclose`; must apply STRATYN's `AdjOHLC = RawOHLC * (adj_close / close)` consistently. 3) Enforce exact column names and UTC/IST date normalization. |
| **Quant (`QP-01..04`)** | Daily OHLCV (`>= 60–100` bars) formatted via `_format_quant_df()` (lowercase + UTC `timestamp` + `adj_close`). | **YES** (from Yahoo `1d` bars), once converted from `.pkl` to shared Parquet/DataFrame. | Prevent symbol mismatches (`NIFTY` vs `^NSEI` vs `NIFTY 50`) via a canonical symbol registry. |
| **Hybrid PPO Selector** | `104`-dim observation (`28` context + `7` regime + `6` portfolio + `56` expert + `7` `SP-05`). | **NO** (currently broken). | 1) Restore `meta_rl/data/oof_experience_generator.py` (`CONTEXT_FEATURES`). 2) Fix `predictor.py:135` (`causal_trail_ret_20` hardcoded `0.0`). 3) **Do NOT** add Market Lab's 23 swing strategies to `Discrete(9)` or alter existing checkpoints. |

## 2. Timestamp, Universe & Lookahead Guardrails
- **Timezone Alignment:** Market Lab mixes IST (`lab/bars.py`) and UTC (`sm/feed.py`, `sx/smc.py`), while STRATYN `quant_adapters.py` expects UTC timestamps and `ml_v2_adapters.py` normalizes dates. Standardize on **UTC timestamps + explicit IST trading-date key** in the shared data layer.
- **No Live-Bar Lookahead:** ML V2 and Quant (`QP-01..04`) expect **completed daily close bars** (`t` close -> `t+1` open). Never feed partial intraday Market Lab `spark` bars into daily `SP-01..05` or `QP-01..04` models as if they were closed daily bars.
- **Separation of Concerns:** Keep Market Lab's 23 daily swing strategies (`lab/swing.py`) and SMC (`sx/smc.py`) as **independent Python intelligence signals** displayed alongside STRATYN, without altering STRATYN's frozen checkpoints.

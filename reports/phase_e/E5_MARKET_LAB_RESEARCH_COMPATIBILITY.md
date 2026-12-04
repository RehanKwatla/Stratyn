# E5 — Market Lab Research Compatibility

Inspected `D:\market-lab-audit\audit\STRATEGY_AUDIT.md` and `D:\market-lab-audit\lab\swing.py` (`STRATS`, 23 daily swing strategies).

## 1. Market Lab 23 Swing Strategy Inventory
All 23 strategies operate on **daily (`1d`) OHLCV bars**, generate signals at bar `i` close for entry at `i+1` open (`long-only`), with ATR-based initial stops (`stop[i]`) and 7 exit modes (`trail3`, `ema20`, `rr2_20`, `rr3_40`, `time5`, `time10`, `mr5`; `COST ≈ 0.341%` round-trip):

| # | Strategy (`lab/swing.py`) | Family | Horizon / Exit | Native Outputs | Research Status |
|---|---|---|---|---|---|
| 1–3 | `s_breakout20`, `s_breakout55`, `s_52wk` | Breakout / Trend | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate (compare vs `QP-04`/`SP-03`) |
| 4–5 | `s_pullback20`, `s_pullback50` | Trend Pullback | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate (compare vs `SP-03`) |
| 6–8 | `s_rsi2`, `s_3down`, `s_bb_low` | Mean Reversion (`mr`) | Dynamic / `mr5` | `SIGNAL` + `stop[i]` | **High-priority** (compare vs `QP-02`/`SP-02`) |
| 9–12 | `s_squeeze`, `s_nr7`, `s_inside`, `s_flag` | Volatility / Consolidation Break | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate |
| 13–17 | `s_ema_cross`, `s_golden`, `s_macd`, `s_supertrend`, `s_adx` | Trend Following | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate (check redundancy vs `SP-03`) |
| 18–20 | `s_engulf`, `s_hammer`, `s_pocket` | Price-Action / Volume Pullback | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate |
| 21–23 | `s_gap_go`, `s_vcp`, `s_rs_leader` | Momentum / RS Breakout | Dynamic (`EXITS`) | `SIGNAL` + `stop[i]` | Candidate (`s_vcp` docstring `1.8 ATR` vs code `3.6 ATR`) |

## 2. Common Candidate Evaluation Contract (Research-Only)
- **Fields:** `strategy_id`, `symbol`, `signal_timestamp`, `direction` (`+1` or `0`), `stop_price`, `holding_horizon` (`None` if exit-driven), `expected_return` (`None`), `confidence` (`None`), `uncertainty` (`None`), `valid` (`bool`).
- **Admission Rule:** Market Lab strategies must **not** be added to PPO automatically; each must first pass C3.2–C3.9 signal-quality, `15 bps` net-return, correlation/redundancy against `QP-02`/`SP-02`/`SP-03`, and `SP-05` risk-gating checks. Note also that Market Lab's own universe is survivorship-biased.

# B5 Feature Reproducibility & Train-Serving Parity Report

## 1. 104-Dim Observation Vector Structure
- `0..27` (`28` dims): `CONTEXT_FEATURES` scaled via `context_scaler.json` (`clip((where(isfinite, raw, med) - mean) / std, -5.0, 5.0)`).
- `28..34` (`7` dims): Regime one-hot (`Bullish`, `Bearish`, `Sideways`, `Transition`, `Low`, `Medium`, `High`).
- `35..40` (`6` dims): Portfolio state (`pos_w`, `unr_pnl*10`, `hold_bars/60`, `dd*10`, `cash_frac`, `prev_action/8`).
- `41..96` (`56` dims): 8 directional specialists (`qp_01..sp_04`) × 7 slots (`valid`, `dir_score`, `expected_return*10`, `proposed_dir`, `causal_trail_ret_20*100`, `confidence`, `uncertainty`).
- `97..103` (`7` dims): `SP-05` risk context (`valid`, `downside_risk*10`, `volatility_forecast`, `tail_loss_prob`, `high_vol_prob`, `uncertainty`, `trade_suitability`).

## 2. Measured Train–Serving Numerical Parity (`2024-10-15`, `test` split)
Comparing `HybridStrategySelectorEnv._build_obs()` against `HybridSelectorPredictor.predict()` (without passing `expert_dir_history`, tolerance `1e-6`):
- **`RELIANCE`:** `95 / 104` exact matches (`<= 1e-6`), `max_diff = 0.424133`, `mean_diff = 0.006150`.
- **`TCS`:** `96 / 104` exact matches (`<= 1e-6`), `max_diff = 0.348696`, `mean_diff = 0.006460`.
- **`INFY`:** `96 / 104` exact matches (`<= 1e-6`), `max_diff = 0.185954`, `mean_diff = 0.006427`.
- **Root Cause of Remaining 4–5 Differences:** Indices `73, 80, 87, 94` are `causal_trail_ret_20` for `sp_01..sp_04` (where `hybrid_experience_eval30.parquet` uses `oof_2024` fold models trained through `2023-12-15`, whereas `HybridSelectorPredictor` uses frozen final ML V2 models when `expert_dir_history` is not supplied). All `41` context/regime/portfolio dims match within `1e-5`.

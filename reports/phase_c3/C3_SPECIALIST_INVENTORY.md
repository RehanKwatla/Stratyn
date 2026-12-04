# C3.1 Specialist Inventory & Interface Audit

## 1. Directional & Risk Specialist Inventory
All 9 specialists are wrapped via `meta_rl/experts/` (`adapter_registry.py`, `quant_adapters.py`, `ml_v2_adapters.py`, `schemas.py`):

| ID | Family | Model Type | Artifact / Config Path & Hash | Native Horizon | Output Contract |
|---|---|---|---|---|---|
| `QP-01` | Momentum | Rule-based Quant | `quant_layer/artifacts/quant/phase_2_2/calibration/frozen_configs.json` (`7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9`) | 1-bar / dynamic | `SpecialistOutput` (`direction ∈ {-1,0,+1}`, `directional_score ∈ [-1,1]`, `confidence ∈ [0,1]`) |
| `QP-02` | Mean Reversion | Rule-based Quant | `frozen_configs.json` (`C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8`) | 1-bar / dynamic | `SpecialistOutput` |
| `QP-03` | Trend Following | Rule-based Quant | `frozen_configs.json` (`17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1`) | 1-bar / dynamic | `SpecialistOutput` |
| `QP-04` | Breakout | Rule-based Quant | `frozen_configs.json` (`8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99`) | 1-bar / dynamic | `SpecialistOutput` |
| `SP-01` | Momentum ML V2 | `linear_baseline` (`200` params) | `trained_agents_v2/01_momentum` (`5e8efdf2e46d1a234968509d5186fc2a1dd95f97f6fe83d684c7edff90007b23`) | `10` days (`sp01_target_fwd_ret_10`) | `SpecialistOutput` (calibrated probs + reg) |
| `SP-02` | Mean Rev ML V2 | `gru_multitask` (`50,309` params) | `trained_agents_v2/02_mean_reversion` (`a3b2b2888363422a3b0c81e4d18e25b7c6c20f0d2ead8a07803f7eb6306b30f0`) | `5` days (`sp02_target_fwd_ret_5`) | `SpecialistOutput` |
| `SP-03` | Trend ML V2 | `linear_baseline` (`215` params) | `trained_agents_v2/03_trend_following` (`5e064a1598e1422590357de33fd44e849c76924a16a177212ed1f94bc5e084ac`) | `20` days (`sp03_target_trend_score_20`, `sp03_target_fwd_ret_20`) | `SpecialistOutput` |
| `SP-04` | Breakout ML V2 | `linear_baseline` (`322` params) | `trained_agents_v2/04_breakout` (`5d281a0cea8203694a454b04c83aeac8cf0864ec040597c7416e789d26bc6adb`) | `10` days (`sp04_target_fwd_ret_10`) | `SpecialistOutput` |
| `SP-05` | Conservative Risk | `gru_multitask` (`50,885` params) | `trained_agents_v2/05_conservative` (`ae5670a16c0e0acaf2f806a01f9d04f21a8178135b5d24da81510331858a4b41`) | `10` days (`sp05_target_fwd_rv_10`, `tail_loss_prob`, `high_vol_prob`) | `RiskSpecialistOutput` (**non-directional**) |

## 2. Interface & Horizon Differences
- `QP-01..04` are deterministic rule-based `quant_layer` strategies evaluated bar-by-bar; `SP-01..04` are ML V2 multi-task models trained on `5d`, `10d`, or `20d` horizons (`v2_panel_master.parquet` `train` `2007-11-01..2022-12-30`, `val` `2023-01-16..2024-09-30`, OOF folds `oof_2018..oof_2024` in `hybrid_experience_eval30.parquet`).
- `SP-05` outputs `downside_risk`, `volatility_forecast`, `tail_loss_prob`, `high_vol_prob`, `uncertainty`, and `trade_suitability` — it has **no** `direction` or `directional_score`.

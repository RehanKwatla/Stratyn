# B2 Risk Configuration Audit

## 1. Summary of Findings
There is a documented configuration discrepancy between the Meta-RL training/evaluation runtime defaults (`meta_rl/environment/risk_controller.py`) and the JSON configuration file (`artifacts/meta_rl/configs/hybrid_training_config.json`).

| Parameter | `RiskConfig` (`risk_controller.py:14-21`) | `hybrid_training_config.json` (`execution_and_risk`) | `quant_layer` `RiskLimitsConfig` (`quant_layer/.../risk_controller.py:19-28`) |
| --- | --- | --- | --- |
| `max_position_weight` | `0.95` | `0.80` | `0.25` (overridden by `RiskConfig.max_position_weight` at init) |
| `position_stop_loss` | `0.06` | `0.05` | N/A (enforced in `DeterministicRiskController`) |
| `max_holding_bars` | `60` | Not specified | N/A |
| `halt_drawdown` / `max_drawdown_limit` | `0.12` | `0.10` | `0.15` (overridden by `RiskConfig.halt_drawdown` at init) |
| `flatten_drawdown` | `0.20` | Not specified | N/A |
| `market_stress_dd` | `0.14` | Not specified | N/A |
| `daily_loss_limit` | Hardcoded `0.10` when constructing `RiskLimitsConfig` | Not specified | `0.03` |
| `allow_short_selling` | `False` | Not specified | `False` |

## 2. Provenance & Runtime Behavior
- Both `HybridStrategySelectorEnv` (`meta_rl/environment/trading_env.py`) and `HybridSelectorPredictor` (`meta_rl/inference/predictor.py`) instantiate `DeterministicRiskController(RiskConfig())` using the Python dataclass defaults (`0.95 / 0.06 / 0.12`).
- Neither training nor serving previously read `artifacts/meta_rl/configs/hybrid_training_config.json`.
- **Decision:** Because all frozen PPO checkpoints (`ppo_selector_hybrid_final.zip`, SHA-256 `C98F83B54AE820AD46D6A167C3A9E41D1CC9EE011C3A838E7CB503B318CF2141`) and `final_test_evaluation.json` were trained and evaluated under `0.95 / 0.06 / 0.12`, altering `RiskConfig()` defaults silently would invalidate frozen model assumptions. Instead, `RiskConfig()` defaults were preserved and a non-breaking `@classmethod RiskConfig.from_training_config(config_path)` loader was added to `meta_rl/environment/risk_controller.py` so callers can explicitly load `hybrid_training_config.json` when desired.

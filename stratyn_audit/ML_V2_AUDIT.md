# STRATYN — ML V2 MODEL INTEGRITY AUDIT

## 1. Checkpoint & Artifact Verification (`trained_agents_v2/`)
All 5 specialists (`SP-01..SP-05`) have verified SHA-256 hashes across all 4 manifest files (`model`, `preprocessing`, `calibrators`, `config`) and passed `trained_agents_v2/tests/test_v2_suite.py` (**8/8 passed** in `16.35s`, with `InconsistentVersionWarning`: pickled under `scikit-learn 1.9.1`, loaded under `1.9.0`).

| ID | Dir & File | Arch (`n_params`) | Seq Len | Features | Role | Entry Thresh | Test ROC-AUC / IC (`individual_model_performance.json`) |
|---|---|---|---|---:|---|---|---|
| **SP-01** | `01_momentum/model_v2.pkl` | `linear_baseline` (`200`) | 30 | 40 | `DIRECTIONAL` | `0.0` | `fwd_ret_10` Spearman `0.023`; `cont_long` AUC `0.5314`, `cont_short` `0.5374`, `exh` `0.5825` |
| **SP-02** | `02_mean_reversion/model_v2.pt` | `gru_multitask` (`50,309`, `hidden=64, L=2, drop=0.25`) | 30 | 42 | `DIRECTIONAL` | `0.06` | `fwd_ret_5` Spearman `0.0466`; `rev_long` AUC `0.5309`, `rev_short` `0.5503` |
| **SP-03** | `03_trend_following/model_v2.pkl` | `linear_baseline` (`215`) | 30 | 43 | `DIRECTIONAL` | `0.0` | `fwd_ret_20` Spearman `0.0877`; `uptrend_persist` AUC `0.5219`, `deterioration` `0.6810` |
| **SP-04** | `04_breakout/model_v2.pkl` | `linear_baseline` (`322`) | 30 | 46 | `DIRECTIONAL` | `0.0` | `fwd_ret_10` Spearman `0.0194`; `brk_up` AUC `0.5453`, `vol_exp` `0.7339` |
| **SP-05** | `05_conservative/model_v2.pt` | `gru_multitask` (`50,885`, `hidden=64, L=2, drop=0.25`) | 30 | 45 | **`RISK_ONLY`** | `None` | `fwd_rv_10` Spearman `0.5722`; `tail_loss` AUC `0.6097`, `high_vol` `0.7824` |

## 2. Preprocessing, Calibration & SP-05 Role Separation
- **Preprocessing Parity (`PASS`):** `SpecialistV2Model` (`trained_agents_v2/common/specialist_model.py`) loads `preprocessing_v2.pkl` and `config_v2.json` (`feature_columns` exact order) and applies `apply_preprocessor()` identically in training and inference.
- **Calibration (`PASS`):** `TemperatureCalibrator` (`evaluation.py:95-116`) fits 1-parameter logit temperature scaling on Validation NLL only.
- **SP-05 Role Separation (`PASS`):** `SP-05` has `role = "RISK_ONLY"` in `config_v2.json`, returns `directional_score = 0.0` and `expected_return = None` in `specialist_model.py:124-134`, and is wrapped by `SP05RiskAdapter` (`ml_v2_adapters.py:129-173`) which cannot be selected as a directional action.
- **Determinism & Fail-Closed (`PASS`):** `MLV2DirectionalAdapter` and `SP05RiskAdapter` verify SHA-256 on init and return `validity=False, ABSTAIN` on missing benchmark or `< 310` bars.
- **Empirical Alpha Note:** Directional ML V2 specialists have weak out-of-sample return IC (`0.019–0.088`) and continuation/reversal AUC (`0.52–0.55`), whereas risk/volatility targets (`SP-05` `high_vol_prob` `0.7824`, `SP-04` `vol_expansion` `0.7339`) are substantially stronger.

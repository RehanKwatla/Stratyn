# C3.2 Independent Signal Quality (`meta_split="test"`, `n = 7,290`)

## 1. Directional Specialists (`QP-01..04`, `SP-01..04`)
Target: next-bar execution return `exec_ret_1d` (`> 0` for Long `+1`, `< 0` for Short `-1`). Conditional accuracy (`cond_acc`) excludes neutral (`0`) predictions; `pIC`/`sIC` measure `dir_score` correlation with `exec_ret_1d`.

| Specialist | Coverage | Long / Short / Neutral | Cond. Acc | Bal. Acc | Precision / Recall / F1 | Pearson IC / Spearman IC |
|---|---|---|---|---|---|---|
| `QP-01` | `1.000` | `34.0% / 40.5% / 25.4%` | `48.45%` | `48.27%` | `0.4607 / 0.4383 / 0.4492` | `-0.0356 / -0.0444` |
| `QP-02` | `1.000` | `42.1% / 34.8% / 23.2%` | **`51.50%`** | **`51.71%`** | `0.4941 / 0.5651 / 0.5272` | **`+0.0307 / +0.0366`** |
| `QP-03` | `1.000` | `16.1% / 22.3% / 61.6%` | `47.93%` | `47.56%` | `0.4481 / 0.3945 / 0.4196` | `-0.0333 / -0.0364` |
| `QP-04` | `1.000` | `3.3% / 3.4% / 93.3%` | `47.03%` | `47.01%` | `0.4344 / 0.4670 / 0.4501` | `-0.0026 / -0.0195` |
| `SP-01` | `1.000` | `47.8% / 52.2% / 0.0%` | `50.11%` | `50.02%` | `0.4806 / 0.4777 / 0.4792` | `+0.0198 / +0.0216` |
| `SP-02` | `1.000` | `56.2% / 12.4% / 31.4%` | `50.25%` | `51.61%` | `0.4885 / 0.8354 / 0.6165` | `+0.0169 / +0.0300` |
| `SP-03` | `1.000` | `69.6% / 30.4% / 0.0%` | `50.41%` | `51.18%` | `0.4889 / 0.7087 / 0.5786` | `+0.0120 / +0.0191` |
| `SP-04` | `1.000` | `71.7% / 28.3% / 0.0%` | `48.94%` | `49.80%` | `0.4790 / 0.7153 / 0.5738` | `+0.0122 / +0.0123` |

**ML V2 Native-Horizon IC (`meta_split="test"`, `n = 7,290`):**
- `SP-01` vs `sp01_target_fwd_ret_10`: `pIC = -0.0002`, `sIC = -0.0114`
- `SP-02` vs `sp02_target_fwd_ret_5`: `pIC = +0.0411`, `sIC = +0.0360`
- `SP-03` vs `sp03_target_fwd_ret_20`: `pIC = +0.0319`, `sIC = +0.0230`
- `SP-04` vs `sp04_target_fwd_ret_10`: `pIC = -0.0103`, `sIC = -0.0299`

## 2. SP-05 Risk & Uncertainty Specialist (`meta_split="test"`, `n = 7,290`, `valid_rate = 1.0000`)
- `sp_05_volatility_forecast` vs `sp05_target_fwd_rv_10`: **`pearson_ic = 0.6217`, `spearman_ic = 0.6860`**
- `sp_05_downside_risk` vs `sp05_target_downside_risk_10`: **`pearson_ic = 0.3580`, `spearman_ic = 0.3388`**
- `sp_05_trade_suitability` vs `sp05_target_suitability`: **`pearson_ic = 0.3472`, `spearman_ic = 0.3416`**
- `sp_05_tail_loss_prob` vs `sp05_target_tail_loss_prob` (`pos_rate = 44.84%`): `roc_auc = 0.6738`, `brier = 0.2266`, `FPR@0.5 = 0.2477`, `FNR@0.5 = 0.5353`
- `sp_05_high_vol_prob` vs `sp05_target_high_vol_prob` (`pos_rate = 27.75%`): **`roc_auc = 0.8618`**, `brier = 0.1331`, `FPR@0.5 = 0.1069`, `FNR@0.5 = 0.4093`

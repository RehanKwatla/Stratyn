# C3.7 Confidence & Uncertainty Analysis (`meta_split="test"`)

## 1. Directional Specialist Confidence Buckets (Long `exec_ret_1d` Win Rate & Mean Return)
| Specialist | `(0.0, 0.5]` (`n` / `win` / `mean`) | `(0.5, 0.7]` (`n` / `win` / `mean`) | `(0.7, 1.0]` (`n` / `win` / `mean`) |
|---|---|---|---|
| `QP-01` | `539` / `51.21%` / `-0.000302` | `529` / `42.91%` / `-0.002543` | `1,413` / `45.29%` / `-0.000529` |
| `QP-02` | `279` / `51.61%` / `+0.002525` | `775` / `52.26%` / `+0.001508` | `2,012` / `48.01%` / `+0.000689` |
| `QP-03` | `84` / `48.81%` / `+0.000582` | `962` / `45.22%` / `-0.000902` | `130` / `39.23%` / `-0.005580` |
| `QP-04` | `0` | `75` / `48.00%` / `+0.001400` | `169` / `41.42%` / `+0.002251` |
| `SP-01..04` | `100%` (`3,481 / 4,094 / 5,077 / 5,230`) | `0` | `0` |

## 2. Findings
- **ML V2 Confidence Compression:** All 4 ML directional specialists (`SP-01..04`) output `confidence <= 0.50` on `100%` of `test` observations, providing zero differentiation above `0.50`.
- **Quant Confidence Inversion:** Higher Quant confidence (`> 0.70`) corresponds to **lower** win rates and lower mean returns for `QP-01`, `QP-02`, and `QP-03`.
- **`SP-05` Risk Calibration:** `SP-05` achieves strong ranking (`sp_05_volatility_forecast` `sIC = 0.6860`, `sp_05_high_vol_prob` `AUC = 0.8618`, `sp_05_trade_suitability` `sIC = 0.3416`), though `sp_05_tail_loss_prob` has `FNR@0.5 = 53.53%` (conservative threshold).

# C3.8 Unseen Symbol Validation

Verified against `artifacts/ml/v2/evaluation/cross_symbol_validation.json` and `artifacts/ml/v2/data_audit/universe_manifest.json`:

| Specialist | `train_pool_test` (`n=57,896`: pIC / sIC / DirAcc) | `unseen_100_test` (`n=19,298`: pIC / sIC / DirAcc) | `eval_30_test` (`n=5,790`: pIC / sIC / DirAcc) | `unseen_100_clf` (`ROC-AUC` / `ECE`) |
|---|---|---|---|---|
| `SP-01` | `0.0432` / `0.0316` / `54.11%` | `0.0461` / `0.0585` / `57.95%` | `0.0465` / `0.0296` / `52.97%` | `0.5368` / `0.10226` |
| `SP-02` | `0.0360` / `0.0466` / `51.00%` | `0.0432` / `0.0353` / `51.73%` | `0.0412` / `0.0418` / `50.44%` | `0.5439` / `0.05393` |
| `SP-03` | `0.0600` / `0.0571` / `54.74%` | `0.0715` / `0.1031` / `58.61%` | `0.0610` / `0.0530` / `53.11%` | `0.5162` / `0.15040` |
| `SP-04` | `0.0368` / `0.0194` / `50.25%` | `0.0434` / `0.0415` / `49.60%` | `0.0062` / `-0.0045` / `49.24%` | `0.5506` / `0.07802` |
| `SP-05` (Risk) | `0.2216` / `0.2336` / `N/A` | `0.1932` / `0.1641` / `N/A` | `0.3316` / `0.3108` / `N/A` | `0.5650` / `0.07457` |

- **Key Observations:** `SP-03` and `SP-01` retain positive IC and `57.95%–58.61%` directional accuracy on `unseen_100_test`, whereas `SP-04` degrades on `eval_30_test` (`sIC = -0.0045`, `49.24%`). `eval_30` and `unseen_100` share `2` overlapping symbols, and both are survivorship-conditioned (`ended_before_2026_01_count = 0`).
- **PPO Limitation:** PPO unseen-symbol generalization is **INCONCLUSIVE** because no `unseen_100` PPO experience panel exists.

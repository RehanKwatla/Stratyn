# C3.6 Marginal Contribution Analysis (`meta_split="test"`, `15 bps`)

Evaluated a deterministic confidence-weighted ensemble (`ALL_8`, selecting `argmax(dir_score * confidence)` when `> 0`, else `NO_TRADE`) and Leave-One-Out (LOO) ablations via `evaluate_policy_on_split`:

| Configuration | Net Return | Delta Net Ret (`ALL_8 - LOO`) | Sharpe | Delta Sharpe (`ALL_8 - LOO`) | Max DD | Trades |
|---|---|---|---|---|---|---|
| `ALL_8` (Baseline) | `-0.07677` | - | `-1.916` | - | `-0.09673` | `210` |
| `LOO-QP-01` | `-0.07344` | `-0.00332` | `-2.027` | `+0.111` | `-0.08922` | `210` |
| `LOO-QP-02` | `-0.07448` | `-0.00229` | `-1.787` | `-0.130` | `-0.09907` | `242` |
| `LOO-QP-03` | `-0.07509` | `-0.00168` | `-1.918` | `+0.002` | `-0.09379` | `210` |
| `LOO-QP-04` | `-0.07656` | `-0.00020` | `-1.911` | `-0.005` | `-0.09644` | `210` |
| `LOO-SP-01` | `-0.07677` | `0.00000` | `-1.916` | `0.000` | `-0.09673` | `210` |
| `LOO-SP-02` | `-0.07748` | **`+0.00072`** | `-1.944` | **`+0.028`** | `-0.09546` | `212` |
| `LOO-SP-03` | `-0.07556` | `-0.00120` | `-1.879` | `-0.037` | `-0.09555` | `208` |
| `LOO-SP-04` | `-0.07677` | `0.00000` | `-1.916` | `0.000` | `-0.09673` | `210` |
| **`ALL_8 + SP-05 Gate`** | **`-0.01909`** | **`+0.05768`** | **`-0.454`** | **`+1.462`** | **`-0.06456`** | `193` (`exp=22.1%`) |

- **Key Finding:** `SP-01` and `SP-04` have `0.000` marginal impact because `SP-03` dominates them in the collinear linear cluster and ML confidences are `<= 0.50`. Adding **`SP-05` as a risk-context gate** (`sp_05_high_vol_prob <= 0.5` and `sp_05_trade_suitability >= 0.5`) delivers by far the largest improvement (`+1.462` Sharpe, `-33%` drawdown).

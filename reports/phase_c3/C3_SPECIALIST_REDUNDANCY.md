# C3.5 Specialist Redundancy & Correlation (`meta_split="test"`, `n = 7,290`)

## 1. Pairwise `dir_score` Pearson Correlation Matrix
| | `QP-01` | `QP-02` | `QP-03` | `QP-04` | `SP-01` | `SP-02` | `SP-03` | `SP-04` |
|---|---|---|---|---|---|---|---|---|
| `QP-01` | `1.000` | **`-0.936`** | `+0.498` | `+0.392` | `+0.029` | `-0.062` | `+0.121` | `+0.248` |
| `QP-02` | **`-0.936`** | `1.000` | `-0.446` | `-0.403` | `-0.045` | `+0.025` | `-0.134` | `-0.255` |
| `QP-03` | `+0.498` | `-0.446` | `1.000` | `+0.178` | `+0.065` | `-0.031` | `+0.043` | `+0.016` |
| `QP-04` | `+0.392` | `-0.403` | `+0.178` | `1.000` | `-0.087` | `-0.098` | `-0.003` | `+0.074` |
| `SP-01` | `+0.029` | `-0.045` | `+0.065` | `-0.087` | `1.000` | `+0.543` | **`+0.889`** | **`+0.753`** |
| `SP-02` | `-0.062` | `+0.025` | `-0.031` | `-0.098` | `+0.543` | `1.000` | `+0.510` | `+0.408` |
| `SP-03` | `+0.121` | `-0.134` | `+0.043` | `-0.003` | **`+0.889`** | `+0.510` | `1.000` | **`+0.815`** |
| `SP-04` | `+0.248` | `-0.255` | `+0.016` | `+0.074` | **`+0.753`** | `+0.408` | **`+0.815`** | `1.000` |

## 2. Root-Cause Attribution
1. **ML Linear Cluster (`SP-01`, `SP-03`, `SP-04`):** `0.753–0.889` correlation caused by shared `linear_baseline` architecture (`200–322` params) trained on the same `v2_panel_master.parquet` feature set.
2. **Quant Momentum vs. Mean Reversion (`QP-01` vs `QP-02`):** `-0.936` anti-correlation reflects exact opposite-sign indicator rules on the same price series.
3. **Cross-Family Orthogonality:** Quant vs. ML V2 correlations are low (`-0.255` to `+0.248`), confirming genuine cross-family diversity.

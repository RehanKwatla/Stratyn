# C3.9 Specialist Stability & Statistical Reliability (`meta_split="test"`, `n = 241` days)

- **Block-Bootstrap Sharpe 95% CIs (`block=5, B=500`):**
  - `QP-01`: `-1.711 [-3.11, 0.33]`
  - `QP-02`: `-0.324 [-2.50, 1.74]`
  - `QP-03`: `-1.712 [-3.14, -0.17]` (statistically negative)
  - `QP-04`: `-0.191 [-1.89, 1.73]` (only `244` long signals across `7,290` rows — low-sample)
  - `SP-01`: `-0.500 [-2.22, 1.94]`
  - `SP-02`: `-0.331 [-1.88, 2.08]`
  - `SP-03`: `-0.625 [-2.53, 1.38]`
  - `SP-04`: `-0.656 [-2.44, 1.75]`
- **Multiple-Testing & Sample-Size Caveat:** Across 8 directional specialists on a single `241`-day `test` window (`30` survivorship-conditioned symbols), no standalone directional specialist achieves a statistically positive Sharpe ratio after `15 bps` costs. Only `SP-05` risk/volatility ranking (`sIC = 0.6860`, `AUC = 0.8618`) exhibits strong statistical reliability.

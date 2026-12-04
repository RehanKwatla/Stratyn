# C3.10 Specialist Eligibility & Classification

| Specialist | Signal Quality (`test`) | Economic Value (`15 bps`) | Redundancy | Regime Behavior | Generalization (`unseen_100`) | Classification | Evidence |
|---|---|---|---|---|---|---|---|
| `QP-01` | `48.45%` acc, `sIC=-0.0444` | `-0.07494` (`SR=-1.711`) | `-0.936` vs `QP-02` | Negative in Bear/Trans | N/A | **EXCLUDE FROM NEXT TRAINING CANDIDATE POOL** | Worst standalone return & negative IC |
| `QP-02` | `51.50%` acc, `sIC=+0.0366` | `-0.01300`, `L-S=+0.00184` | Orthogonal to ML | Strong in Bull/Bear/HighVol | N/A | **RETAIN** | Best Quant accuracy, IC & `L-S` spread |
| `QP-03` | `47.93%` acc, `sIC=-0.0364` | `-0.04155` (`SR=-1.712`) | `+0.498` vs `QP-01` | Negative in Bear/Bull/Trans | N/A | **EXCLUDE FROM NEXT TRAINING CANDIDATE POOL** | Strictly negative 95% Sharpe CI `[-3.14, -0.17]` |
| `QP-04` | `47.03%` acc, `93.3%` neutral | `-0.00766`, `L-S=-0.00075` | Low (`0.39` vs `QP-01`) | Low sample (`<100`/regime) | N/A | **RESTRICT** | High-neutrality filter only (`6.7%` active) |
| `SP-01` | `50.11%` acc, native `sIC=-0.0114` | `-0.01745`, `L-S=+0.00042` | `0.889` vs `SP-03` | Positive in Sideways/HighVol | `sIC=0.0585`, `57.95%` | **INVESTIGATE** | `unseen_100` positive, but `0.000` LOO & collinear |
| `SP-02` | `50.25%` acc, native `sIC=+0.0360` | `-0.01468`, `L-S=+0.00157` | Moderate (`0.41–0.54`) | Positive in Bear/HighVol | `sIC=0.0353`, `51.73%` | **RETAIN** | Positive native IC, `L-S` & LOO (`+0.028` SR) |
| `SP-03` | `50.41%` acc, native `sIC=+0.0230` | `-0.02489`, `L-S=+0.00114` | `0.889` vs `SP-01` | Best ML in Bear/HighVol | `sIC=0.1031`, `58.61%` | **RETAIN** | Best ML `unseen_100` IC & positive native IC |
| `SP-04` | `48.94%` acc, native `sIC=-0.0299` | `-0.02775`, `L-S=-0.00049` | `0.815` vs `SP-03` | Negative in Trans/Low/Med | `sIC=0.0415`, `eval30=-0.0045` | **EXCLUDE FROM NEXT TRAINING CANDIDATE POOL** | Negative native IC, negative `L-S`, `0.000` LOO |
| `SP-05` | `rv_10 sIC=0.6860`, `AUC=0.8618` | **`+1.462` SR gate** | Risk-only | Identifies `High` vol | `pIC=0.1932` | **RETAIN** (Risk Context) | Strongest predictive & risk-gate contribution |

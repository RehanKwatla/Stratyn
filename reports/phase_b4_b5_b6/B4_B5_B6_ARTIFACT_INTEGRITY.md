# B4 + B5 + B6 Protected Artifact Integrity

All protected artifacts were verified via `Get-FileHash -Algorithm SHA256` before and after all Stage 7 edits and remained **byte-for-byte identical**:

| Artifact | Verified SHA-256 | Status |
| --- | --- | --- |
| `meta_rl/models/final/ppo_selector_hybrid_final.zip` | `C98F83B54AE820AD46D6A167C3A9E41D1CC9EE011C3A838E7CB503B318CF2141` | UNCHANGED |
| `meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip` | `D5B44A5B6F65691CD99B01B1F9C9A21EFC3B81EC9B48B8B8C44A939B99F276F8` | UNCHANGED |
| `meta_rl/models/final/frozen_selector_config.json` | `B8CA2824ADF87E53D28CDAB2D852CF671AB53474031D234F0D66DA959999045C` | UNCHANGED |
| `meta_rl/models/final/context_scaler.json` | `DAF825C4B36F2E908FAFCB29A0ADE73C28265B0C633A5BD0EF414E48D8A5EC29` | UNCHANGED |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | UNCHANGED |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` | UNCHANGED |

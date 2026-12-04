# B2 + B3 Test Results

All tests were executed in `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`) with `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"` and `-p no:cacheprovider`.

## 1. Final Combined Regression Run (Post-Edit)
Command:
```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; D:\06_MetaRL\.venv311\Scripts\python.exe -m pytest -p no:cacheprovider meta_rl/tests/test_b2_b3_suite.py meta_rl/tests/test_feature_parity.py meta_rl/tests/test_meta_rl_suite.py trained_agents_v2/tests/test_v2_suite.py -q
```
Result: **`47 passed in 59.50s`** (`0 failed`, `0 skipped`).

Breakdown:
- `meta_rl/tests/test_b2_b3_suite.py`: `23 passed` (verified standalone in `18.95s` and in combined run)
- `meta_rl/tests/test_feature_parity.py`: `9 passed`
- `meta_rl/tests/test_meta_rl_suite.py`: `7 passed`
- `trained_agents_v2/tests/test_v2_suite.py`: `8 passed`

## 2. Protected Artifact SHA-256 Verification
All 7 protected artifacts matched baseline hashes byte-for-byte after all edits:
- `meta_rl/models/final/ppo_selector_hybrid_final.zip`: `C98F83B54AE820AD46D6A167C3A9E41D1CC9EE011C3A838E7CB503B318CF2141`
- `meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip`: `D5B44A5B6F65691CD99B01B1F9C9A21EFC3B81EC9B48B8B8C44A939B99F276F8`
- `meta_rl/models/final/frozen_selector_config.json`: `B8CA2824ADF87E53D28CDAB2D852CF671AB53474031D234F0D66DA959999045C`
- `meta_rl/models/final/context_scaler.json`: `DAF825C4B36F2E908FAFCB29A0ADE73C28265B0C633A5BD0EF414E48D8A5EC29`
- `Data/Raw/indian-market-historical-ohlcv.csv`: `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`
- `Data/Raw/indian-market-historical-ohlcv.corrupted-backup-20261204-143229.csv`: `BAB05DC2F94E67EEDF97B6EC9F618D98053BADF7B523CDCCB6C6DDE7C154901D`
- `Data/meta_rl/hybrid_experience_eval30.parquet`: `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1`

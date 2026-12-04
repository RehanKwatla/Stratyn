# B5 Dataset Integrity Report

## 1. Verified Dataset Inventory & Hashes
| Dataset | Rows | Cols | Symbols | Date Range | Duplicates `(symbol, date)` | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `7,967,459` | 7+ | `2,704` | `1991-01-02..2026-10-25` | `0` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` |
| `artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet` | `7,512,813` | `17` | `1,895` | `1991-01-02..2026-10-23` | `0` | N/A (rebuilt in Phase A) |
| `artifacts/ml/v2/datasets/v2_panel_master.parquet` | `1,415,297` | `167` | `400` | `2007-11-01..2026-10-23` | `0` | N/A (rebuilt in Phase A) |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `65,120` | `251` | `30` | `2018-01-01..2026-10-23` | `0` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` |

## 2. Anomaly & Survivorship Audit
- Raw CSV contains `1,240` non-positive price rows and `1` `high < low` row; `adjusted_ohlcv_stocks.parquet` has `0` bad OHLC rows and `337,922` zero-volume rows (explicitly guarded in `DeliveryExecutionEngine` via `ZERO_VOLUME_SUSPENDED`).
- **Survivorship Bias Limitation:** Per `artifacts/ml/v2/data_audit/universe_manifest.json`, `ended_before_2026_01_count = 0` (`2,632` active through `2026-10`). The raw dataset and the 30-symbol `stratified_eval_30` cohort are **not free from survivorship bias**; delisted/merged symbols that ceased trading before 2026 are absent.

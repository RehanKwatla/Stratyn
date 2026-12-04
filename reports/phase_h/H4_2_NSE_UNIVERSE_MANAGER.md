# Phase H4.2 — NSE Universe Manager

## 1. Implementation (`intelligence_service/flow_engine/universe_manager.py`)

- `NSEUniverseManager.discover_from_file(master_path, fo_symbols, expected_count=2766)`:
  - Supports both raw Upstox `NSE.json` (`segment == 'NSE_EQ'`, `instrument_type == 'EQ'`) and `upstox-instruments-map.json` (`entries[]`).
  - Excludes non-equity instruments (`NSE_FO`, `BE`, etc.), normalizes `symbol_id` (`strip().upper()`), validates mandatory `symbol_id` and `instrument_key`, and deduplicates safely.
  - Validates `valid == expected_count` (`2766`) and raises `ValueError` on mismatch rather than silently accepting a changed universe.
- `NSEUniverseManager.sync_to_db(report, deactivate_missing=False)`:
  - Idempotently upserts `instruments` (`ON CONFLICT DO NOTHING`) and `nse_universe_registry` (`ON CONFLICT DO UPDATE`).
  - Supports non-destructive `is_active = FALSE` reconciliation without deleting existing rows.

## 2. Live Import Counts (`D:\tredye-noti-audit\data\upstox-instruments-map.json`)

- **Total Discovered:** `2,766`
- **Valid:** `2,766` (including `218` F&O symbols from `last-live-snapshot.json`, 100% overlap)
- **Duplicate / Rejected:** `0` / `0`
- **Second-Run Idempotency:** `inserted = 0`, `updated = 2,766`, total `nse_universe_registry` rows = `2,766`.

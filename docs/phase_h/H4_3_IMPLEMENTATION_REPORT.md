# Phase H4.3 — Implementation Report

## 1. Implemented Modules (`intelligence_service/flow_engine/`)

1. **`tredye_data_adapter.py` (`TredyeDataAdapter`, `TredyeFetchResult`):**
   - Connects to `http://127.0.0.1:4600` (`/api/state`, `/api/stock/:symbol`, `/api/ob/live/snapshot`, `/api/edge-report`) with configurable timeout (`2.0s`), short-lived response cache (`1.0s`), canonical symbol normalization, UTC timestamp parsing, and fail-closed error handling (`UNAVAILABLE` / `ERROR`).
2. **`tredye_flow_context_adapter.py` (`TredyeFlowContextAdapter`, `NormalizedFlowContext`, `CVDMetric`, `AggressorIntelligence`, `CapabilityStatus`):**
   - Normalizes `ltp`, `vwap`, `poc`, `val`, `vah`, `buyPct`, `bookBuyPct`, `imb`, `rupeeFlowCr`, `strengthScore`, `agree`, `totalChecks`, `cvd`, `aggressor` (`min_samples_required = 20`), and `primaryOB`.
   - Preserves missing metrics as `None` (never coerced to `0.0`) and keeps trade aggressor, order-book imbalance, buy percentage, and CVD strictly distinct.
3. **`tredye_candidate_adapter.py` (`TredyeCandidateAdapter`):**
   - Converts `BULL` / `BEAR` validated flow context into `CandidateSignal` (`source_type="tredye_noti"`, `evaluation_status="UNVALUATED"`, `confidence=None`, `expected_return=None`, `uncertainty=None`, `prediction_horizon="exit_driven"`).
   - Extended `SourceType` in `integration/candidate_contract.py` backward-compatibly to `Literal["quant", "ml_v2", "market_lab", "tredye_noti"]`.
4. **`tredye_event_adapter.py` (`TredyeEventAdapter`, `NormalizedTredyeEvent`):**
   - Parses Tredye SSE `/api/events` and alert payloads, normalizes UTC timestamps, deduplicates with a bounded `deque(maxlen=2000)`, handles disconnects/malformed JSON without blocking, and persists to `tredye_event_log` (`ON CONFLICT (event_id) DO NOTHING`).
5. **`market_flow_engine.py` (`MarketFlowIntelligenceEngine`, `FlowIntelligenceResult`):**
   - Orchestrates data fetch, freshness validation, context normalization, dominance classification (`BULL`, `BEAR`, `FLAT`, `UNAVAILABLE` aligned with Tredye `NEUTRAL_BANDS`), contextual candidate generation, transactional `intraday_flow_snapshots` persistence, `source_capabilities` upsert, and Redis short-lived context caching.
6. **FastAPI Integration (`intelligence_service/config.py`, `dependencies.py`, `main.py`):**
   - Added `tredye_url` (`TREDYE_URL=http://127.0.0.1:4600`) and wired `container.flow_engine` into `ServiceContainer` without breaking any H3 endpoints.

## 2. Database Changes (`infra/migrations/003_source_availability.sql`)

- Created `source_capabilities` table tracking `(symbol_id, capability, source_name)` across `PRICE`, `OHLCV`, `TICK`, `ORDER_FLOW`, `AGGRESSOR`, `CVD`, `ORDER_BLOCKS`, `MARKET_EVENTS` independently of `nse_universe_registry.feed_tier`.

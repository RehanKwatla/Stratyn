# H1 — End-to-End Data Flow & Failure Handling

## 1. Primary Pipeline Flow
```
Market Lab (or Parquet Offline Snapshot)
  ──► Rust Data Gateway (auth, rate-limit, request ID)
  ──► Validation & Normalization (integration/market_data.py: CanonicalSymbolMapper, IST->UTC, validate_ohlcv_frame)
  ──► TimescaleDB / Redis / Parquet persistence
  ──► Python Intelligence Service (Quant QP-02, ML SP-02/03, SP-05, Market Lab 23 Swing, Causal Smart Money)
  ──► CandidateSignal (SCHEMA_VERSION 1.0.0, None-preserving)
  ──► Strategy Selection (horizon grouping, SP-05 context, NO_TRADE fallback)
  ──► DeterministicRiskController + quant_layer RiskController (final authority)
  ──► DeliveryExecutionEngine (PAPER_TRADING_ONLY=True, next_open, 15 bps)
  ──► PortfolioState + PostgreSQL Ledger
  ──► Tokio Event Bus ──► [WebSocket Clients (Frontend)] + [Tredy Noti Adapter (when spec provided)]
```

## 2. Failure & Degradation Behavior
- **Market Lab Offline:** Historical training/research continues via `ParquetHistoricalProvider` / TimescaleDB snapshots. Live quote requests return `STALE_OR_MISSING_DATA`; no fabricated quotes.
- **Stale / Invalid OHLCV:** `validate_ohlcv_frame()` / `MarketLabLiveQuoteProvider` rejects with `STALE_OR_MISSING_DATA`; Selection emits `NO_TRADE` and emits `FEED_STALE` event.
- **Python Intelligence Service Down / Timeout:** Rust Gateway circuit-breaks (`503 Service Unavailable`) and does not submit orders; open positions remain governed by fail-closed risk rules.
- **Risk Rejection (`REJECTED`):** `RiskExecutionBridge` skips `DeliveryExecutionEngine`; `PortfolioState` is strictly immutable.
- **Tredy Noti Unavailable:** Event Bus logs delivery failure without blocking risk/execution or crashing the gateway.

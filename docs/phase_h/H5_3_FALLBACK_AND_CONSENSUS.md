# Phase H5.3 — Fallback & Strategy Consensus

**Status:** `PASS`

- **Fallback:** Triggered on `META_RL_UNAVAILABLE`, `META_RL_TIMEOUT`, `META_RL_ERROR`, `INVALID_POLICY_RECOMMENDATION`, or stale/unavailable market state. Never forces a trade (`NO_TRADE` when no eligible candidates exist).
- **Correlation Guard:** `StrategyConsensusEngine` allocates an equal `1 / N_families` budget per active source family (`quant`, `ml_v2`, `market_lab`, `tredye_noti`), preventing 23 correlated `market_lab` strategies from drowning out Quant/ML signals by count alone.
- **Conflict Transparency:** Preserves `bullish_score`, `bearish_score`, `disagreement_ratio`, `contributing_strategies`, `excluded_strategies`, and `reason_codes`.

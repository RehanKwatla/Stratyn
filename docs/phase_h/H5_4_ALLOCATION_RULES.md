# Phase H5.4 — Allocation & Exit Rules

**Status:** `PASS`

1. **Deterministic Limits:** Default `PortfolioConstraints` aligns `max_position_weight = 0.95`, `max_total_exposure = 0.95`, and `allow_short_selling = False` with `meta_rl/environment/risk_controller.py` `RiskConfig`.
2. **Entry Gating:** New entries (`BUY` or permitted short `SELL`) cannot exceed remaining `max_total_exposure`, `max_position_weight`, `max_sector_exposure`, `max_simultaneous_positions`, or `available_capital`.
3. **SELL Exit Preservation:** `SELL` on an existing long position (`direction == 1`) is **never** blocked by entry-side constraints (`max_simultaneous_positions`, `max_total_exposure`, `max_position_weight`).
4. **Short-Selling Guard:** Short entries fail closed (`SHORT_NOT_PERMITTED`) unless both `allow_short_selling` and `short_borrow_available` are explicitly `True`.

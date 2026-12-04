# E7 — Trading Economics and Execution Research

- **Baseline Assumptions (Verified):** `next_open` (`t+1`) execution, `next2_open` (`t+2`) mark, `15 bps` one-way cost (`30 bps` round-trip), `min_trade_notional = 100.0`, long-only (`allow_short_selling = False`).
- **Position Sizing:** Confidence-based sizing (`max_position_weight * max(0.35, conf)`) is unreliable today because ML confidences are compressed `<= 0.50` and Quant confidences are inverted (C3.7). Fixed equal-weight or `SP-05` volatility-scaled risk-budget sizing (`min(max_w, target_vol / sp_05_volatility_forecast)`) is recommended over uncalibrated confidence sizing.
- **Short Selling:** Not executable in current Indian equity delivery mode (`allow_short_selling = False`); short-side `L - S` spreads are theoretical only without borrow availability, SLB fees, and margin modeling.
- **Execution Realism Gaps:** Current simulator models zero-volume suspension (`ZERO_VOLUME_SUSPENDED`) but does not model partial fills from volume participation limits or dynamic gap-slippage beyond the `15 bps` flat one-way assumption.

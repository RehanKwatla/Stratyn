"""Deterministic Position Sizing (H5.4)."""
from __future__ import annotations

import math

from integration.orchestration.contracts import PortfolioConstraints


def compute_position_size(
    target_capital: float,
    price: float,
    constraints: PortfolioConstraints,
    volatility_forecast: float | None = None,
    adv_volume: float | None = None,
) -> tuple[float, float, list[str]]:
    """Compute (final_capital, shares, reasons) without inventing volatility or leverage."""
    reasons: list[str] = []
    if not math.isfinite(price) or price <= 0.0:
        return 0.0, 0.0, ["INVALID_PRICE"]
    if not math.isfinite(target_capital) or target_capital <= 0.0:
        return 0.0, 0.0, ["ZERO_TARGET_CAPITAL"]

    cap = float(target_capital)
    # Optional volatility scaling only when genuine volatility_forecast is provided
    if volatility_forecast is not None and math.isfinite(volatility_forecast) and volatility_forecast > 0.35:
        scale = max(0.25, 0.35 / float(volatility_forecast))
        cap *= scale
        reasons.append("VOLATILITY_SCALED")

    # Optional liquidity cap when genuine ADV/volume is provided
    if adv_volume is not None and math.isfinite(adv_volume) and adv_volume > 0.0:
        max_liq_notional = float(adv_volume) * price * constraints.max_adv_participation
        if cap > max_liq_notional:
            cap = max_liq_notional
            reasons.append("LIQUIDITY_CAPPED")

    if cap < constraints.min_trade_notional:
        return 0.0, 0.0, reasons + ["BELOW_MIN_TRADE_NOTIONAL"]

    qty = cap / price
    return round(cap, 2), round(qty, 6), reasons

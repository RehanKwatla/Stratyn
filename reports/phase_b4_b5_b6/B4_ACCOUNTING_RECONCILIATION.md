# B4 Accounting & Portfolio Reconciliation

## 1. Cost & Cash Formulas (`meta_rl/environment/execution_engine.py`)
- **BUY:** `max_affordable = cash / (1 + cost_rate)`, `buy_notional = min(delta_notional, max_affordable)`, `cost = buy_notional * 0.0015`, `cash -= (buy_notional + cost)`. Fees are deducted **exactly once**.
- **SELL:** `shares_sold = min(shares, sell_notional / fill_price)`, `actual_notional = shares_sold * fill_price`, `cost = actual_notional * 0.0015`, `realized = shares_sold * (fill_price - avg_entry_price) - cost`, `cash += (actual_notional - cost)`. Fees are deducted **exactly once**.
- **Equity Identity:** `PortfolioState.equity(mark_price) = cash + shares * mark_price`.

## 2. Full-Episode Empirical Reconciliation (`RELIANCE`, `test` split, Seed `777`)
- `final_eq`: `103313.8943`
- `cash`: `68998.7629`
- `shares`: `25.348373`
- `realized_pnl`: `3824.3788`
- `total_costs`: `814.2103`
- `max_eq_err` (`|cash + shares * mark - info["equity"]|` across all 241 steps): `0.00e+00`
- `neg_cash`: `False`
- `bad_w` (`pos_weight < 0` or `> 1`): `False`

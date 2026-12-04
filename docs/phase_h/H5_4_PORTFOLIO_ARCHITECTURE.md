# Phase H5.4 — Portfolio Intelligence Architecture

**Status:** `PASS`

- `portfolio_state.py` (`build_portfolio_snapshot`): Constructs authoritative `PortfolioStateSnapshot` and fails closed (`valid = False`) when `total_value` or `available_capital` is missing or invalid.
- `portfolio_constraints.py` (`validate_entry_constraints`): Enforces `max_position_weight`, `max_total_exposure`, `max_sector_exposure`, and `max_simultaneous_positions` aligned with `RiskConfig`.
- `position_sizing.py` (`compute_position_size`): Deterministic sizing using genuine `volatility_forecast` and `liquidity_volume` when available, without inventing volatility or leverage.
- `portfolio_allocator.py` (`PortfolioAllocator`): Coordinates entry, add-to-position, full/partial long exit, short-selling borrow guard, and audit metadata.

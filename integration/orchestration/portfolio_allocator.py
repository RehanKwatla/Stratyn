"""Deterministic Portfolio Allocation Engine (H5.4)."""
from __future__ import annotations

from integration.orchestration.contracts import (
    AllocationResult,
    MarketStateSnapshot,
    PortfolioConstraints,
    PortfolioStateSnapshot,
    StrategyConsensusResult,
)
from integration.orchestration.portfolio_constraints import (
    current_symbol_exposure,
    validate_entry_constraints,
)
from integration.orchestration.position_sizing import compute_position_size


class PortfolioAllocator:
    """Deterministically allocates capital under explicit portfolio, exposure, short, and exit rules."""

    def allocate(
        self,
        decision_id: str,
        consensus: StrategyConsensusResult,
        market_state: MarketStateSnapshot,
        portfolio: PortfolioStateSnapshot,
        constraints: PortfolioConstraints,
        price: float | None,
        sector: str | None = None,
    ) -> AllocationResult:
        if not portfolio.valid:
            return AllocationResult(
                decision_id=decision_id,
                portfolio_snapshot_id=portfolio.snapshot_id,
                approved=False,
                capital_before=portfolio.available_capital,
                capital_after=portfolio.available_capital,
                reasons=["INVALID_OR_MISSING_PORTFOLIO_STATE"],
                config_version=constraints.config_version,
            )

        if price is None or price <= 0.0:
            return AllocationResult(
                decision_id=decision_id,
                portfolio_snapshot_id=portfolio.snapshot_id,
                approved=False,
                capital_before=portfolio.available_capital,
                capital_after=portfolio.available_capital,
                reasons=["INVALID_OR_UNAVAILABLE_PRICE"],
                config_version=constraints.config_version,
            )

        existing = portfolio.positions.get(consensus.symbol)

        if consensus.action in ("HOLD", "NO_TRADE"):
            return AllocationResult(
                decision_id=decision_id,
                portfolio_snapshot_id=portfolio.snapshot_id,
                approved=True,
                proposed_capital=0.0,
                proposed_quantity=0.0,
                target_weight=current_symbol_exposure(portfolio, consensus.symbol),
                capital_before=portfolio.available_capital,
                capital_after=portfolio.available_capital,
                reasons=[f"ACTION_{consensus.action}"],
                config_version=constraints.config_version,
            )

        # SELL: exit existing long (never blocked by entry-side constraints!) or short-sell if permitted
        if consensus.action == "SELL":
            if existing is not None and existing.direction == 1:
                exit_qty = existing.quantity
                exit_cap = round(exit_qty * price, 2)
                return AllocationResult(
                    decision_id=decision_id,
                    portfolio_snapshot_id=portfolio.snapshot_id,
                    approved=True,
                    proposed_capital=exit_cap,
                    proposed_quantity=-exit_qty,
                    target_weight=0.0,
                    capital_before=portfolio.available_capital,
                    capital_after=round(portfolio.available_capital + exit_cap, 2),
                    constraints_applied=["EXIT_EXISTING_LONG"],
                    reasons=["VALID_LONG_EXIT"],
                    config_version=constraints.config_version,
                )
            if not constraints.allow_short_selling or not constraints.short_borrow_available:
                return AllocationResult(
                    decision_id=decision_id,
                    portfolio_snapshot_id=portfolio.snapshot_id,
                    approved=False,
                    capital_before=portfolio.available_capital,
                    capital_after=portfolio.available_capital,
                    constraints_applied=["SHORT_SELLING_DISABLED_OR_NO_BORROW"],
                    reasons=["SHORT_NOT_PERMITTED"],
                    config_version=constraints.config_version,
                )

        # BUY (or permitted short): check entry constraints
        max_inc_w, applied, rej_reasons = validate_entry_constraints(
            symbol=consensus.symbol,
            sector=sector,
            portfolio=portfolio,
            constraints=constraints,
        )
        if max_inc_w <= 0.0:
            return AllocationResult(
                decision_id=decision_id,
                portfolio_snapshot_id=portfolio.snapshot_id,
                approved=False,
                capital_before=portfolio.available_capital,
                capital_after=portfolio.available_capital,
                constraints_applied=applied,
                reasons=rej_reasons,
                config_version=constraints.config_version,
            )

        raw_budget = min(portfolio.available_capital, portfolio.total_value * max_inc_w)
        prop_cap, prop_qty, size_reasons = compute_position_size(
            target_capital=raw_budget,
            price=price,
            constraints=constraints,
            volatility_forecast=market_state.volatility_forecast,
            adv_volume=market_state.liquidity_volume,
        )
        if prop_cap <= 0.0 or prop_qty <= 0.0:
            return AllocationResult(
                decision_id=decision_id,
                portfolio_snapshot_id=portfolio.snapshot_id,
                approved=False,
                capital_before=portfolio.available_capital,
                capital_after=portfolio.available_capital,
                constraints_applied=applied,
                reasons=size_reasons,
                config_version=constraints.config_version,
            )

        sym_w_after = current_symbol_exposure(portfolio, consensus.symbol) + (prop_cap / portfolio.total_value)
        signed_qty = prop_qty if consensus.action == "BUY" else -prop_qty
        return AllocationResult(
            decision_id=decision_id,
            portfolio_snapshot_id=portfolio.snapshot_id,
            approved=True,
            proposed_capital=prop_cap,
            proposed_quantity=signed_qty,
            target_weight=round(sym_w_after, 6),
            capital_before=portfolio.available_capital,
            capital_after=round(portfolio.available_capital - prop_cap, 2),
            constraints_applied=applied,
            reasons=["ALLOCATION_APPROVED"] + size_reasons,
            config_version=constraints.config_version,
        )

"""Orchestration service for causal candidate selection and paper-only simulation."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from integration.candidate_contract import CandidateSignal, HorizonType
from integration.market_data import normalize_ist_to_utc
from integration.risk_execution_bridge import BridgeOutcome, PAPER_TRADING_ONLY, RiskExecutionBridge
from integration.stratyn_adapters import RiskAssessment
from meta_rl.environment.portfolio_manager import PortfolioState


class OrchestrationService:
    """Enforces eligibility, freshness, horizon compatibility, SP-05 gating, and RiskExecutionBridge."""

    def __init__(self, bridge: RiskExecutionBridge | None = None) -> None:
        self.bridge = bridge or RiskExecutionBridge()

    def select_candidate(
        self,
        candidates: list[CandidateSignal],
        risk_ctx: RiskAssessment,
        as_of: datetime | None = None,
        compatible_horizons: Iterable[HorizonType] | None = None,
        max_age_seconds: float = 86400.0 * 7.0,
    ) -> tuple[CandidateSignal | None, list[str], int]:
        ref_ts = normalize_ist_to_utc(as_of) if as_of is not None else datetime.now(timezone.utc)
        allowed_horizons = set(compatible_horizons) if compatible_horizons else None

        eligible_pool: list[CandidateSignal] = []
        reasons: list[str] = []

        for c in candidates:
            if not c.validity:
                continue
            if c.evaluation_status != "ELIGIBLE":
                continue
            if c.direction == 0:
                continue
            if c.is_stale(ref_ts, max_age_seconds=max_age_seconds):
                continue
            if allowed_horizons is not None and c.prediction_horizon not in allowed_horizons:
                continue
            eligible_pool.append(c)

        if not eligible_pool:
            return None, ["NO_ELIGIBLE_CANDIDATES"], 0

        if risk_ctx.risk_classification == "HIGH":
            longs_only = all(c.direction > 0 for c in eligible_pool)
            if longs_only:
                return None, ["SP05_HIGH_RISK_NO_TRADE"], len(eligible_pool)

        # Group by compatible horizon and check directional conflict within the top horizon
        by_horizon: dict[str, list[CandidateSignal]] = {}
        for c in eligible_pool:
            by_horizon.setdefault(c.prediction_horizon, []).append(c)

        # Deterministic ranking: highest confidence (None -> 0.0), then expected_return, then candidate_id
        def _score(c: CandidateSignal) -> tuple[float, float, str]:
            return (
                c.confidence if c.confidence is not None else 0.0,
                c.expected_return if c.expected_return is not None else 0.0,
                c.candidate_id,
            )

        best_horizon_group = max(
            by_horizon.values(),
            key=lambda grp: max(_score(c) for c in grp),
        )
        directions = {c.direction for c in best_horizon_group}
        if len(directions) > 1:
            return None, ["DIRECTIONAL_CONFLICT_NO_TRADE"], len(eligible_pool)

        selected = max(best_horizon_group, key=_score)
        reasons.append(f"SELECTED:{selected.strategy_id}:{selected.prediction_horizon}")
        return selected, reasons, len(eligible_pool)

    def simulate(
        self,
        candidate: CandidateSignal,
        portfolio: PortfolioState,
        fill_price: float,
        mark_price: float,
        market_bench_dd_60: float = 0.0,
        daily_return: float = 0.0,
        is_zero_volume: bool = False,
        risk_ctx: RiskAssessment | None = None,
    ) -> BridgeOutcome:
        if not PAPER_TRADING_ONLY or not self.bridge.paper_trading_only:
            raise RuntimeError("PAPER_TRADING_ONLY=True enforcement violation")

        snapshot = PortfolioState(
            initial_capital=portfolio.initial_capital,
            cash=portfolio.cash,
            shares=portfolio.shares,
            avg_entry_price=portfolio.avg_entry_price,
            realized_pnl=portfolio.realized_pnl,
            holding_bars=portfolio.holding_bars,
            peak_equity=portfolio.peak_equity,
            last_equity=portfolio.last_equity,
        )
        outcome = self.bridge.process_candidate(
            candidate=candidate,
            portfolio=snapshot,
            fill_price=fill_price,
            mark_price=mark_price,
            market_bench_dd_60=market_bench_dd_60,
            daily_return=daily_return,
            is_zero_volume=is_zero_volume,
            risk_ctx=risk_ctx,
        )
        # Only commit portfolio mutation when risk_decision is approved and executed
        if outcome.risk_decision.approved and outcome.execution_result.executed:
            portfolio.cash = snapshot.cash
            portfolio.shares = snapshot.shares
            portfolio.avg_entry_price = snapshot.avg_entry_price
            portfolio.realized_pnl = snapshot.realized_pnl
            portfolio.holding_bars = snapshot.holding_bars
            portfolio.peak_equity = snapshot.peak_equity
            portfolio.last_equity = snapshot.last_equity
        return outcome

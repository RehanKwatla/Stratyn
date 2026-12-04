"""Final Risk-Aware Decision Orchestrator (H5.5)."""
from __future__ import annotations

from datetime import datetime, timezone
import uuid
from typing import Any

from integration.candidate_contract import CandidateSignal
from integration.orchestration.audit import compute_inputs_hash
from integration.orchestration.candidate_aggregator import CandidateAggregator
from integration.orchestration.contracts import (
    MarketStateSnapshot,
    OrchestrationAction,
    OrchestrationDecision,
    PortfolioConstraints,
    PortfolioStateSnapshot,
)
from integration.orchestration.deterministic_controller import DeterministicOrchestrationController
from integration.orchestration.portfolio_allocator import PortfolioAllocator
from integration.risk_execution_bridge import PAPER_TRADING_ONLY, RiskExecutionBridge
from meta_rl.environment.portfolio_manager import PortfolioState


class RiskAwareDecisionEngine:
    """Connects H5.2 Aggregator -> H5.3 Orchestrator -> H5.4 Allocator -> SP-05 & RiskExecutionBridge."""

    def __init__(
        self,
        aggregator: CandidateAggregator | None = None,
        controller: DeterministicOrchestrationController | None = None,
        allocator: PortfolioAllocator | None = None,
        bridge: RiskExecutionBridge | None = None,
    ) -> None:
        if not PAPER_TRADING_ONLY:
            raise RuntimeError("PAPER_TRADING_ONLY must remain True")
        self.aggregator = aggregator or CandidateAggregator()
        self.controller = controller or DeterministicOrchestrationController()
        self.allocator = allocator or PortfolioAllocator()
        self.bridge = bridge or RiskExecutionBridge()

    def decide(
        self,
        symbol: str,
        candidates: list[CandidateSignal],
        market_state: MarketStateSnapshot,
        portfolio: PortfolioStateSnapshot,
        constraints: PortfolioConstraints,
        price: float | None,
        risk_ctx: Any | None = None,
        sector: str | None = None,
        execute_paper: bool = False,
        as_of_utc: datetime | None = None,
    ) -> OrchestrationDecision:
        canon = symbol.strip().upper()
        now_utc = as_of_utc or datetime.now(timezone.utc)
        decision_id = f"dec-{uuid.uuid4().hex[:16]}"

        agg = self.aggregator.aggregate(canon, candidates, as_of_utc=now_utc)
        meta_rec, consensus = self.controller.orchestrate(agg, market_state)
        alloc = self.allocator.allocate(
            decision_id=decision_id,
            consensus=consensus,
            market_state=market_state,
            portfolio=portfolio,
            constraints=constraints,
            price=price,
            sector=sector,
        )

        sp05_cls = getattr(risk_ctx, "risk_classification", None) if risk_ctx is not None else None
        final_action: OrchestrationAction = consensus.action
        risk_approved = False
        risk_reasons: list[str] = []
        executed = False
        exec_status = "NOT_EXECUTED"

        if consensus.action in ("HOLD", "NO_TRADE"):
            final_action = consensus.action
            risk_approved = consensus.action == "HOLD"
            risk_reasons = list(consensus.reason_codes)
        elif not alloc.approved:
            final_action = "NO_TRADE"
            risk_approved = False
            risk_reasons = ["PORTFOLIO_ALLOCATION_REJECTED"] + alloc.reasons
        elif consensus.selected_candidate is None or price is None or price <= 0.0:
            final_action = "NO_TRADE"
            risk_approved = False
            risk_reasons = ["MISSING_SELECTED_CANDIDATE_OR_PRICE"]
        else:
            existing = portfolio.positions.get(canon)
            p_state = PortfolioState(
                initial_capital=max(portfolio.total_value, 1.0),
                cash=portfolio.available_capital,
                shares=existing.quantity if (existing and existing.direction == 1) else 0.0,
                avg_entry_price=existing.avg_entry_price if existing else 0.0,
                holding_bars=existing.holding_bars if existing else 0,
            )
            outcome = self.bridge.process_candidate(
                candidate=consensus.selected_candidate,
                portfolio=p_state,
                fill_price=price,
                mark_price=price,
                risk_ctx=risk_ctx,
            )
            risk_approved = outcome.risk_decision.approved
            risk_reasons = list(outcome.risk_decision.reasons)
            if not risk_approved:
                final_action = "NO_TRADE"
                exec_status = "RISK_REJECTED"
            elif execute_paper:
                executed = outcome.execution_result.executed
                exec_status = outcome.execution_result.reason
            else:
                exec_status = "APPROVED_DRY_RUN"

        inputs_hash = compute_inputs_hash(
            {
                "symbol": canon,
                "candidate_ids": [c.candidate_id for c in candidates],
                "market_state_freshness": market_state.data_freshness,
                "policy_version": meta_rec.policy_version,
                "constraints_version": constraints.config_version,
                "price": price,
            }
        )

        explanation = (
            f"action={final_action}; strategy={consensus.selected_strategy}; "
            f"meta_rl={meta_rec.used_meta_rl}; fallback={meta_rec.fallback_used}; "
            f"alloc_approved={alloc.approved}; sp05={sp05_cls}; risk_approved={risk_approved}"
        )

        return OrchestrationDecision(
            decision_id=decision_id,
            symbol=canon,
            action=final_action,
            paper_trading_only=True,
            selected_strategy=consensus.selected_strategy,
            contributing_strategies=consensus.contributing_strategies,
            strategy_weights=consensus.strategy_weights,
            consensus=consensus,
            meta_policy=meta_rec,
            allocation=alloc,
            sp05_risk_classification=sp05_cls,
            risk_approved=risk_approved,
            risk_reasons=risk_reasons,
            executed=executed,
            execution_status=exec_status,
            decision_timestamp_utc=now_utc,
            data_freshness=market_state.data_freshness,
            source_attribution=agg.source_distribution,
            explanation=explanation,
            inputs_hash=inputs_hash,
            persisted=False,
        )

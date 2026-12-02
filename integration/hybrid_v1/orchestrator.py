"""Remediated HybridIntelligenceOrchestrator with isolated adapter resilience, fail-closed RiskController, and ExecutionSimulator/BacktestPortfolio wiring."""

from __future__ import annotations

import logging
import math
import sys
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .adapters import MLSpecialistAdapter, QUANT_ROOT, QuantSpecialistAdapter, build_default_adapters
from .fusion import DIRECTIONAL_ML_IDS, FusionMode, SignalFusionEngine
from .market_context import MarketContextBuilder
from .schemas import DataQualityStatus, HybridDecisionRecord, StandardizedAction, UnifiedSpecialistOutput

if str(QUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_ROOT))

from models.quant_engine.backtesting.execution_simulator import ExecutionConfig, ExecutionSimulator
from models.quant_engine.backtesting.portfolio import BacktestPortfolio
from models.quant_engine.common.signal_schema import SignalDirection, StrategySignal
from models.quant_engine.portfolio_risk_quant.risk_controller import RiskController, RiskLimitsConfig

logger = logging.getLogger("stratyn.hybrid_v1")

# Documented NSE equity sector mapping for known universe symbols (never fabricated for unknown symbols)
KNOWN_NSE_SECTORS: dict[str, str] = {
    "HDFCBANK": "Financials", "ICICIBANK": "Financials", "SBIN": "Financials", "IDBI": "Financials",
    "INFY": "IT", "TCS": "IT",
    "SUNPHARMA": "Healthcare",
    "RELIANCE": "Energy",
    "SAIL": "Materials", "TATASTEEL": "Materials", "TATACHEM": "Materials",
    "ITC": "Consumer Staples", "HINDUNILVR": "Consumer Staples",
    "LT": "Industrials", "BHARTIARTL": "Communication Services",
}


class HybridIntelligenceOrchestrator:
    """Unified, fail-closed orchestrator for Quant + ML hybrid intelligence + execution."""

    VERSION = "1.1.0"

    def __init__(
        self,
        quant_adapters: dict[str, QuantSpecialistAdapter] | None = None,
        ml_adapters: dict[str, MLSpecialistAdapter] | None = None,
        fusion_engine: SignalFusionEngine | None = None,
        risk_controller: RiskController | None = None,
        execution_simulator: ExecutionSimulator | None = None,
        initial_capital: float = 100_000.0,
        max_position_weight: float = 0.25,
        sector_map: dict[str, str] | None = None,
        require_sector_mapping: bool = False,
    ):
        if quant_adapters is None or ml_adapters is None:
            q_def, m_def = build_default_adapters()
            self.quant_adapters = quant_adapters if quant_adapters is not None else q_def
            self.ml_adapters = ml_adapters if ml_adapters is not None else m_def
        else:
            self.quant_adapters = quant_adapters
            self.ml_adapters = ml_adapters

        self.context_builder = MarketContextBuilder()
        self.fusion_engine = fusion_engine or SignalFusionEngine(mode=FusionMode.QUANT_ONLY)
        self.risk_controller = risk_controller or RiskController(
            RiskLimitsConfig(
                max_position_weight=max_position_weight,
                max_portfolio_exposure=0.95,
                min_cash_reserve=0.05,
                max_drawdown_limit=0.15,
                daily_loss_limit=0.03,
                allow_short_selling=False,
            )
        )
        self.executor = execution_simulator or ExecutionSimulator(
            ExecutionConfig.indian_equity_delivery(allow_short_selling=False)
        )
        self.portfolio = BacktestPortfolio(initial_capital=initial_capital)
        self.max_position_weight = float(max_position_weight)
        self.sector_map = dict(KNOWN_NSE_SECTORS) if sector_map is None else dict(sector_map)
        self.require_sector_mapping = require_sector_mapping
        self.audit_log: list[dict[str, Any]] = []

    def _safe_log(self, entry: dict[str, Any]) -> None:
        try:
            self.audit_log.append(entry)
        except Exception as exc:
            logger.warning("Audit log append failed: %s", exc)

    @staticmethod
    def _abstain_output(cid: str, ctype: str, ts: datetime, symbol: str, pos: int, exc: Exception) -> UnifiedSpecialistOutput:
        return UnifiedSpecialistOutput(
            component_id=cid,
            component_type=ctype,
            timestamp=ts,
            symbol=symbol,
            action=StandardizedAction.ABSTAIN,
            directional_score=0.0,
            confidence=0.0,
            expected_return=None,
            risk_estimate=None,
            position_state=pos,
            data_quality_status=DataQualityStatus.INFERENCE_ERROR,
            model_or_config_version="error_fallback",
            inference_latency=0.0,
            diagnostic_metadata={"exception_type": type(exc).__name__, "error": str(exc)},
        )

    def evaluate_symbol(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None,
        current_weights: dict[str, float] | None = None,
        current_cash_fraction: float = 1.0,
        current_drawdown: float = 0.0,
        daily_return: float = 0.0,
        portfolio_state: dict[str, float] | None = None,
        liquidity_tier: str = "Medium",
        return_correlations: pd.DataFrame | None = None,
        execute_order: bool = False,
        execution_price: float | None = None,
        bar_volume: float | None = None,
    ) -> HybridDecisionRecord:
        cw = current_weights or {}
        curr_w = float(cw.get(symbol, 0.0))
        pos_state = 1 if curr_w > 1e-6 else (-1 if curr_w < -1e-6 else 0)

        # 1. Shared Market Context
        ctx = self.context_builder.build(symbol, stock_df, benchmark_df, liquidity_tier=liquidity_tier)

        # 2. Isolated Quant Specialist Invocations (Defect 1 fix)
        q_outs: dict[str, UnifiedSpecialistOutput] = {}
        for qid, qad in sorted(self.quant_adapters.items()):
            try:
                q_outs[qid] = qad.predict(symbol, stock_df, position_state=pos_state)
            except Exception as exc:
                q_outs[qid] = self._abstain_output(qid, "QUANT", ctx.timestamp, symbol, pos_state, exc)

        # 3. Isolated ML Specialist Invocations (Defect 1 fix)
        m_outs: dict[str, UnifiedSpecialistOutput] = {}
        for mid, mad in sorted(self.ml_adapters.items()):
            try:
                m_outs[mid] = mad.predict(symbol, stock_df, benchmark_df, position_state=pos_state, portfolio_state=portfolio_state)
            except Exception as exc:
                m_outs[mid] = self._abstain_output(mid, "ML", ctx.timestamp, symbol, pos_state, exc)

        q_avail = sum(1 for o in q_outs.values() if o.action != StandardizedAction.ABSTAIN and o.data_quality_status == DataQualityStatus.OK)
        m_avail = sum(1 for o in m_outs.values() if o.action != StandardizedAction.ABSTAIN and o.data_quality_status == DataQualityStatus.OK)
        m_dir_avail = sum(1 for mid in DIRECTIONAL_ML_IDS if mid in m_outs and m_outs[mid].action != StandardizedAction.ABSTAIN and m_outs[mid].data_quality_status == DataQualityStatus.OK)

        # 4. Signal Fusion (Defect 4 fix: SP-05 separated)
        fres = self.fusion_engine.fuse(q_outs, m_outs, ctx, position_state=pos_state)

        if fres.action == StandardizedAction.BUY:
            prop_w = self.max_position_weight * max(fres.conviction, 0.25)
        elif fres.action == StandardizedAction.SELL:
            prop_w = -self.max_position_weight * max(fres.conviction, 0.25)
        elif fres.action == StandardizedAction.EXIT:
            prop_w = 0.0
        else:
            prop_w = curr_w

        # 5. Fail-Closed Deterministic RiskController Gate (Defect 2 fix)
        risk_approved = False
        app_w = 0.0
        risk_reasons: list[str] = []

        # Validate portfolio state inputs before invoking RiskController
        if not (math.isfinite(current_cash_fraction) and 0.0 <= current_cash_fraction <= 1.0001 and math.isfinite(current_drawdown) and current_drawdown >= 0.0 and math.isfinite(daily_return)):
            risk_reasons.append("INVALID_PORTFOLIO_STATE")
        elif self.require_sector_mapping and symbol not in self.sector_map:
            risk_reasons.append("MISSING_SECTOR_MAPPING")
        else:
            try:
                risk_sig = StrategySignal(
                    strategy_id=f"hybrid_{self.fusion_engine.mode.value}",
                    strategy_type="hybrid_v1",
                    symbol=symbol,
                    timestamp=ctx.timestamp,
                    direction=(
                        SignalDirection.LONG if prop_w > 1e-6 else (SignalDirection.SHORT if prop_w < -1e-6 else SignalDirection.NEUTRAL)
                    ),
                    signal_strength=min(1.0, abs(fres.conviction)) if abs(prop_w) > 1e-6 else 0.0,
                    expected_return=0.0,
                    estimated_risk=float(ctx.rv_20 or 0.20),
                    confidence=float(fres.conviction),
                    holding_period=10 if abs(prop_w) > 1e-6 else 0,
                    valid=(fres.action != StandardizedAction.ABSTAIN),
                    metadata={"fusion_mode": self.fusion_engine.mode.value},
                )
                rdec = self.risk_controller.evaluate_order(
                    signal=risk_sig,
                    proposed_weight=prop_w,
                    current_weights=cw,
                    current_cash_fraction=current_cash_fraction,
                    current_drawdown=current_drawdown,
                    daily_return=daily_return,
                    sector_map=self.sector_map,
                    return_correlations=return_correlations,
                )
                risk_approved = bool(rdec.approved)
                app_w = float(rdec.approved_weight)
                risk_reasons = list(rdec.reasons)
            except Exception as exc:
                risk_approved = False
                app_w = 0.0
                risk_reasons = [f"RISK_CONTROLLER_ERROR:{type(exc).__name__}:{exc}"]

        if not risk_approved:
            app_act = StandardizedAction.HOLD if pos_state == 0 else (StandardizedAction.EXIT if prop_w == 0.0 and "RISK_CONTROLLER_ERROR" not in "".join(risk_reasons) else StandardizedAction.HOLD)
        elif app_w > 1e-6 and pos_state == 0:
            app_act = StandardizedAction.BUY
        elif app_w < -1e-6 and pos_state == 0:
            app_act = StandardizedAction.SELL
        elif abs(app_w) <= 1e-6 and pos_state != 0:
            app_act = StandardizedAction.EXIT
        else:
            app_act = StandardizedAction.HOLD

        # 6. ExecutionSimulator + BacktestPortfolio wiring (Defect 3 fix)
        exec_status = "NOT_EXECUTED"
        exec_fill_dict: dict[str, Any] | None = None
        if execute_order and risk_approved and abs(app_w - curr_w) > 1e-6:
            ref_px = float(execution_price if execution_price is not None else ctx.last_close)
            try:
                cur_prices = {symbol: ref_px}
                equity = float(self.portfolio.mark_to_market(ctx.timestamp, cur_prices))
                cur_qty = float(self.portfolio.positions.get(symbol, 0.0))
                target_qty = (app_w * equity) / ref_px if ref_px > 0 else 0.0
                delta_qty = target_qty - cur_qty
                fill, rej_reason = self.executor.submit_order(
                    timestamp=ctx.timestamp,
                    symbol=symbol,
                    delta_shares=delta_qty,
                    reference_price=ref_px,
                    bar_volume=bar_volume,
                    current_position=cur_qty,
                )
                if fill is not None:
                    if fill.side == "BUY" and (fill.notional + fill.commission) > self.portfolio.cash:
                        exec_status = "REJECTED_INSUFFICIENT_CASH"
                    else:
                        self.portfolio.apply_fill(fill)
                        exec_status = "FILLED"
                        exec_fill_dict = fill.model_dump(mode="json")
                else:
                    exec_status = f"REJECTED_EXECUTION:{rej_reason}"
            except Exception as exc:
                exec_status = f"EXECUTION_ERROR:{type(exc).__name__}:{exc}"
        elif execute_order and not risk_approved:
            exec_status = "BLOCKED_BY_RISK_CONTROLLER"

        all_outs = {**q_outs, **m_outs}
        self._safe_log({
            "timestamp": ctx.timestamp.isoformat(), "symbol": symbol, "fusion_mode": self.fusion_engine.mode.value,
            "proposed_action": fres.action.value, "approved_action": app_act.value,
            "risk_approved": risk_approved, "risk_reasons": risk_reasons, "execution_status": exec_status,
        })

        return HybridDecisionRecord(
            symbol=symbol,
            timestamp=ctx.timestamp,
            fusion_mode=self.fusion_engine.mode.value,
            proposed_action=fres.action,
            proposed_weight=float(prop_w),
            approved_action=app_act,
            approved_weight=app_w,
            risk_approved=risk_approved,
            risk_reasons=risk_reasons,
            agreement_ratio=float(fres.agreement_ratio),
            quant_available=q_avail,
            ml_available=m_avail,
            directional_ml_available=m_dir_avail,
            risk_specialist_assessment=fres.risk_assessment,
            execution_status=exec_status,
            executed_fill=exec_fill_dict,
            no_trade_reason=fres.no_trade_reason,
            market_context=ctx,
            specialist_outputs=all_outs,
        )

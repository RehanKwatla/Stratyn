"""TredyeCandidateAdapter: Converts validated flow context into UNVALUATED CandidateSignal."""
from __future__ import annotations

import math

from integration.candidate_contract import CandidateSignal
from intelligence_service.flow_engine.tredye_flow_context_adapter import NormalizedFlowContext


class TredyeCandidateAdapter:
    """Produces contextual UNVALUATED CandidateSignal objects (None-preserving, never live orders)."""

    def to_candidate(
        self,
        ctx: NormalizedFlowContext,
        dominance_side: str,
        model_version: str = "tredye_flow_v1",
    ) -> CandidateSignal | None:
        if dominance_side not in ("BULL", "BEAR"):
            return None
        if ctx.freshness_status not in ("LIVE", "DELAYED") or ctx.source_ts_utc is None:
            return None

        direction = 1 if dominance_side == "BULL" else -1
        strength_norm: float | None = None
        if ctx.strength_score is not None and math.isfinite(ctx.strength_score):
            mag = max(0.0, min(1.0, abs(ctx.strength_score) / 100.0))
            strength_norm = mag * direction

        stop_price: float | None = None
        if ctx.primary_ob:
            raw_inv = ctx.primary_ob.get("invalidation")
            if raw_inv is not None:
                try:
                    inv_f = float(raw_inv)
                    if math.isfinite(inv_f) and inv_f > 0.0:
                        stop_price = inv_f
                except (TypeError, ValueError):
                    stop_price = None

        ob_tag = (ctx.primary_ob or {}).get("status") or "FLOW"
        return CandidateSignal(
            candidate_id=f"tredye_noti:{ob_tag}:{ctx.symbol}:{int(ctx.source_ts_utc.timestamp())}",
            source_type="tredye_noti",
            strategy_id=f"TREDYE_{ob_tag}",
            model_version=model_version,
            symbol=ctx.symbol,
            signal_timestamp=max(ctx.receive_ts_utc, ctx.source_ts_utc),
            data_timestamp=ctx.source_ts_utc,
            direction=direction,
            prediction_horizon="exit_driven",
            validity=True,
            provenance=ctx.provenance,
            signal_strength=strength_norm,
            # Strictly preserve None: never fabricate confidence or expected_return
            expected_return=None,
            confidence=None,
            uncertainty=None,
            stop_price=stop_price,
            evaluation_status="UNVALUATED",
        )

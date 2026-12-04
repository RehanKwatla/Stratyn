"""Transparent Strategy Consensus Engine with Source-Family Correlation Guard (H5.3)."""
from __future__ import annotations

from integration.orchestration.contracts import (
    CandidateAggregationResult,
    MetaPolicyRecommendation,
    OrchestrationAction,
    StrategyConsensusResult,
)


class StrategyConsensusEngine:
    """Computes consensus across eligible strategies while preventing correlated-family dominance."""

    def evaluate(
        self,
        agg: CandidateAggregationResult,
        policy_rec: MetaPolicyRecommendation,
    ) -> StrategyConsensusResult:
        eligible = [c for c in agg.candidates if c.eligibility_status == "ELIGIBLE"]
        excluded = {
            c.candidate.strategy_id: c.rejection_reasons
            for c in agg.candidates
            if c.eligibility_status != "ELIGIBLE"
        }

        if not eligible:
            return StrategyConsensusResult(
                symbol=agg.symbol,
                action="NO_TRADE",
                excluded_strategies=excluded,
                reason_codes=["NO_ELIGIBLE_CANDIDATES"],
            )

        if policy_rec.used_meta_rl and policy_rec.recommended_strategy == "NO_TRADE" and (policy_rec.no_trade_prob or 0.0) >= 0.5:
            return StrategyConsensusResult(
                symbol=agg.symbol,
                action="NO_TRADE",
                selected_strategy="NO_TRADE",
                excluded_strategies=excluded,
                strategy_weights=policy_rec.strategy_weights,
                reason_codes=["META_RL_NO_TRADE_RECOMMENDED"],
            )

        # Group by source family so e.g. 23 Market Lab strategies cannot drown out Quant/ML
        families: dict[str, list] = {}
        for item in eligible:
            families.setdefault(item.candidate.source_type, []).append(item)

        family_budget = 1.0 / len(families)
        eff_weights: dict[str, float] = {}
        bull_score = 0.0
        bear_score = 0.0
        contributing: list[str] = []

        for fam, items in families.items():
            raw_w = []
            for it in items:
                sid = it.candidate.strategy_id
                pw = policy_rec.strategy_weights.get(sid)
                w = float(pw) if (pw is not None and pw > 0.0) else (1.0 / len(items))
                raw_w.append((it, w))
            fam_sum = sum(w for _, w in raw_w) or 1.0
            for it, w in raw_w:
                norm_w = round((w / fam_sum) * family_budget, 6)
                sid = it.candidate.strategy_id
                eff_weights[sid] = norm_w
                contributing.append(sid)
                strength = abs(it.candidate.signal_strength) if it.candidate.signal_strength is not None else 1.0
                if it.candidate.direction > 0:
                    bull_score += norm_w * strength
                elif it.candidate.direction < 0:
                    bear_score += norm_w * strength

        total_dir = bull_score + bear_score
        disagreement = round(min(bull_score, bear_score) / total_dir, 4) if total_dir > 0 else 0.0

        reasons: list[str] = []
        if bull_score > 0 and bear_score > 0:
            reasons.append("CONFLICTING_SIGNALS_PRESENT")

        action: OrchestrationAction = "NO_TRADE"
        selected_cand = None
        selected_strat = None

        if total_dir <= 1e-9:
            action = "HOLD"
            reasons.append("NEUTRAL_CONSENSUS")
        elif abs(bull_score - bear_score) < 0.05:
            action = "NO_TRADE"
            reasons.append("INSUFFICIENT_DIRECTIONAL_MARGIN")
        elif bull_score > bear_score:
            action = "BUY"
            bull_items = [it for it in eligible if it.candidate.direction > 0]
            best = max(bull_items, key=lambda x: eff_weights.get(x.candidate.strategy_id, 0.0))
            selected_cand = best.candidate
            selected_strat = best.candidate.strategy_id
            reasons.append("BULLISH_CONSENSUS")
        else:
            action = "SELL"
            bear_items = [it for it in eligible if it.candidate.direction < 0]
            best = max(bear_items, key=lambda x: eff_weights.get(x.candidate.strategy_id, 0.0))
            selected_cand = best.candidate
            selected_strat = best.candidate.strategy_id
            reasons.append("BEARISH_CONSENSUS")

        return StrategyConsensusResult(
            symbol=agg.symbol,
            action=action,
            selected_strategy=selected_strat,
            selected_candidate=selected_cand,
            contributing_strategies=sorted(contributing),
            excluded_strategies=excluded,
            strategy_weights=eff_weights,
            bullish_score=round(bull_score, 6),
            bearish_score=round(bear_score, 6),
            disagreement_ratio=disagreement,
            reason_codes=reasons,
        )

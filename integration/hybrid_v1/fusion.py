"""Research-mode Signal Fusion Engine for STRATYN Hybrid V1 (SP-05 separated from directional alpha)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import numpy as np

from .schemas import DataQualityStatus, SharedMarketContext, StandardizedAction, UnifiedSpecialistOutput


class FusionMode(str, Enum):
    QUANT_ONLY = "quant_only"
    ML_ONLY = "ml_only"
    EQUAL_WEIGHT_HYBRID = "equal_weight_hybrid"
    SPECIALIST_AGREEMENT = "specialist_agreement"
    CONFLICT_AWARE = "conflict_aware"
    REGIME_CONDITIONAL = "regime_conditional"


DIRECTIONAL_ML_IDS = ("SP-01", "SP-02", "SP-03", "SP-04")
RISK_ML_IDS = ("SP-05",)

MATCHED_PAIRS = [
    ("QP-01", "SP-01"),
    ("QP-02", "SP-02"),
    ("QP-03", "SP-03"),
    ("QP-04", "SP-04"),
]


@dataclass
class FusionResult:
    action: StandardizedAction
    target_direction: int  # +1, -1, 0
    conviction: float      # [0, 1]
    agreement_ratio: float
    no_trade_reason: str | None = None
    risk_assessment: dict[str, Any] = field(default_factory=dict)


class SignalFusionEngine:
    """Configurable research fusion engine separating directional specialists from SP-05 risk assessment."""

    def __init__(
        self,
        mode: FusionMode | str = FusionMode.QUANT_ONLY,
        min_quant_available: int = 2,
        min_ml_available: int = 2,
        conflict_threshold: float = 0.50,
        regime_weights: dict[str, dict[str, float]] | None = None,
        use_sp05_suitability_filter: bool = False,
    ):
        self.mode = FusionMode(mode)
        self.min_quant_available = min_quant_available
        self.min_ml_available = min_ml_available
        self.conflict_threshold = conflict_threshold
        self.regime_weights = regime_weights or {}
        self.use_sp05_suitability_filter = use_sp05_suitability_filter

    @staticmethod
    def _valid(out: UnifiedSpecialistOutput | None) -> bool:
        return out is not None and out.data_quality_status == DataQualityStatus.OK and out.action != StandardizedAction.ABSTAIN

    def _assess_sp05(self, ml_outputs: dict[str, UnifiedSpecialistOutput], position_state: int) -> dict[str, Any]:
        sp05 = ml_outputs.get("SP-05")
        if not self._valid(sp05):
            return {"available": False, "action": "ABSTAIN", "confidence": 0.0, "suitability_scale": 1.0, "recommends_no_trade": False}
        # SP-05 only assesses trade suitability / risk; never casts a BUY/SELL directional vote.
        rec_no_trade = False
        scale = 1.0
        if position_state == 0 and sp05.action == StandardizedAction.HOLD and sp05.confidence >= 0.80:
            scale = 0.5
            rec_no_trade = True
        elif position_state != 0 and sp05.action == StandardizedAction.EXIT and sp05.confidence >= 0.80:
            scale = 0.5
        return {
            "available": True,
            "action": sp05.action.value,
            "confidence": float(sp05.confidence),
            "suitability_scale": scale,
            "recommends_no_trade": rec_no_trade,
        }

    def fuse(
        self,
        quant_outputs: dict[str, UnifiedSpecialistOutput],
        ml_outputs: dict[str, UnifiedSpecialistOutput],
        context: SharedMarketContext,
        position_state: int = 0,
    ) -> FusionResult:
        q_valid = [o for o in quant_outputs.values() if self._valid(o)]
        # Strictly exclude SP-05 from directional ML list
        m_dir_valid = [ml_outputs[mid] for mid in DIRECTIONAL_ML_IDS if mid in ml_outputs and self._valid(ml_outputs[mid])]
        risk_assess = self._assess_sp05(ml_outputs, position_state)

        def _apply_sp05_suitability(res: FusionResult) -> FusionResult:
            res.risk_assessment = risk_assess
            if self.use_sp05_suitability_filter and risk_assess["available"]:
                if res.action in (StandardizedAction.BUY, StandardizedAction.SELL):
                    if risk_assess["recommends_no_trade"]:
                        return FusionResult(
                            StandardizedAction.HOLD, 0, 0.0, res.agreement_ratio,
                            "sp05_suitability_no_trade", risk_assess
                        )
                    res.conviction = float(res.conviction * risk_assess["suitability_scale"])
            return res

        if self.mode == FusionMode.QUANT_ONLY:
            if len(q_valid) < self.min_quant_available:
                return FusionResult(StandardizedAction.ABSTAIN, 0, 0.0, 0.0, "insufficient_quant_specialists", risk_assess)
            scores = [o.directional_score for o in q_valid]
            avg = float(np.mean(scores))
            signs = [np.sign(s) for s in scores if abs(s) > 1e-6]
            maj = float(np.sign(sum(signs))) if signs else 0.0
            agree = float(np.mean([1.0 if np.sign(s) == maj else 0.0 for s in scores])) if maj != 0 else 1.0
            if maj > 0:
                act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
                return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(avg)), agree))
            if maj < 0:
                act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
                return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(avg)), agree))
            return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "quant_neutral", risk_assess)

        if self.mode == FusionMode.ML_ONLY:
            if len(m_dir_valid) < self.min_ml_available:
                return FusionResult(StandardizedAction.ABSTAIN, 0, 0.0, 0.0, "insufficient_directional_ml_specialists", risk_assess)
            scores = [o.directional_score for o in m_dir_valid]
            avg = float(np.mean(scores))
            agree = float(np.mean([1.0 if np.sign(s) == np.sign(avg) else 0.0 for s in scores])) if abs(avg) > 0.05 else 1.0
            if avg > 0.15:
                act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
                return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(avg)), agree))
            if avg < -0.15:
                act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
                return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(avg)), agree))
            return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "ml_neutral", risk_assess)

        if self.mode == FusionMode.EQUAL_WEIGHT_HYBRID:
            if len(q_valid) < self.min_quant_available or len(m_dir_valid) < self.min_ml_available:
                return FusionResult(StandardizedAction.ABSTAIN, 0, 0.0, 0.0, "insufficient_specialists_for_hybrid", risk_assess)
            q_avg = float(np.mean([o.directional_score for o in q_valid]))
            m_avg = float(np.mean([o.directional_score for o in m_dir_valid]))
            hyb = 0.5 * q_avg + 0.5 * m_avg
            all_s = [o.directional_score for o in q_valid + m_dir_valid]
            agree = float(np.mean([1.0 if np.sign(s) == np.sign(hyb) else 0.0 for s in all_s])) if abs(hyb) > 0.05 else 1.0
            if hyb > 0.10:
                act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
                return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(hyb)), agree))
            if hyb < -0.10:
                act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
                return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(hyb)), agree))
            return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "hybrid_neutral", risk_assess)

        if self.mode == FusionMode.SPECIALIST_AGREEMENT:
            pair_scores = []
            for qid, mid in MATCHED_PAIRS:
                qo, mo = quant_outputs.get(qid), ml_outputs.get(mid)
                if self._valid(qo) and self._valid(mo):
                    qs, ms = np.sign(qo.directional_score), np.sign(mo.directional_score)
                    if qs != 0 and qs == ms:
                        pair_scores.append(0.5 * (qo.directional_score + mo.directional_score))
            if not pair_scores:
                return FusionResult(StandardizedAction.HOLD, 0, 0.0, 0.0, "no_matched_pair_agreement", risk_assess)
            avg = float(np.mean(pair_scores))
            agree = float(len(pair_scores) / len(MATCHED_PAIRS))
            if avg > 0:
                act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
                return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(avg)), agree))
            act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
            return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(avg)), agree))

        if self.mode == FusionMode.CONFLICT_AWARE:
            if len(q_valid) < self.min_quant_available or len(m_dir_valid) < self.min_ml_available:
                return FusionResult(StandardizedAction.ABSTAIN, 0, 0.0, 0.0, "insufficient_specialists", risk_assess)
            q_avg = float(np.mean([o.directional_score for o in q_valid]))
            m_avg = float(np.mean([o.directional_score for o in m_dir_valid]))
            if (q_avg > 0.10 and m_avg < -0.10) or (q_avg < -0.10 and m_avg > 0.10):
                return FusionResult(StandardizedAction.HOLD, 0, 0.0, 0.0, "quant_ml_active_conflict", risk_assess)
            hyb = 0.5 * q_avg + 0.5 * m_avg
            all_s = [o.directional_score for o in q_valid + m_dir_valid]
            agree = float(np.mean([1.0 if np.sign(s) == np.sign(hyb) else 0.0 for s in all_s])) if abs(hyb) > 0.05 else 1.0
            if agree < self.conflict_threshold:
                return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "low_specialist_agreement", risk_assess)
            if hyb > 0.10:
                act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
                return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(hyb) * agree), agree))
            if hyb < -0.10:
                act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
                return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(hyb) * agree), agree))
            return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "conflict_aware_neutral", risk_assess)

        # REGIME_CONDITIONAL (SP-05 excluded from directional weights)
        if len(q_valid) < self.min_quant_available:
            return FusionResult(StandardizedAction.ABSTAIN, 0, 0.0, 0.0, "insufficient_quant", risk_assess)
        if context.is_transition:
            q_avg = float(np.mean([o.directional_score for o in q_valid]))
            if abs(q_avg) < 0.25:
                return FusionResult(StandardizedAction.HOLD, 0, 0.0, 0.0, "transition_regime_no_trade", risk_assess)
        rw = self.regime_weights.get(context.composite_regime, {})
        all_dir_valid = {o.component_id: o for o in q_valid + m_dir_valid}
        if rw:
            w_sum = sum(abs(rw.get(cid, 0.0)) for cid in all_dir_valid)
            score = sum(rw.get(cid, 0.0) * o.directional_score for cid, o in all_dir_valid.items()) / max(w_sum, 1e-8) if w_sum > 0 else float(np.mean([o.directional_score for o in q_valid]))
        else:
            score = float(np.mean([o.directional_score for o in q_valid]))
        agree = float(np.mean([1.0 if np.sign(o.directional_score) == np.sign(score) else 0.0 for o in all_dir_valid.values()])) if abs(score) > 0.05 else 1.0
        if score > 0.10:
            act = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
            return _apply_sp05_suitability(FusionResult(act, 1, min(1.0, abs(score)), agree))
        if score < -0.10:
            act = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
            return _apply_sp05_suitability(FusionResult(act, -1, min(1.0, abs(score)), agree))
        return FusionResult(StandardizedAction.HOLD, 0, 0.0, agree, "regime_neutral", risk_assess)

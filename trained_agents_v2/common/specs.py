"""Unified V2 Specialist Task Specifications and Output Contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from trained_agents_v2.common.features import SPECIALIST_FEATURES


@dataclass
class SpecialistTaskSpec:
    specialist_id: str
    name: str
    role: str              # "DIRECTIONAL" or "RISK_ONLY"
    horizon_bars: int
    feature_columns: list[str]
    reg_targets: list[str]
    clf_targets: list[str]
    primary_reg_target: str
    primary_eval_ret_col: str
    primary_clf_pos: str
    primary_clf_neg: str | None


SPECIALIST_SPECS: dict[str, SpecialistTaskSpec] = {
    "SP-01": SpecialistTaskSpec(
        specialist_id="SP-01",
        name="Momentum ML V2",
        role="DIRECTIONAL",
        horizon_bars=10,
        feature_columns=SPECIALIST_FEATURES["SP-01"],
        reg_targets=["sp01_target_excess_sharpe_10", "sp01_target_fwd_ret_10"],
        clf_targets=["sp01_target_cont_long", "sp01_target_cont_short", "sp01_target_exhaustion"],
        primary_reg_target="sp01_target_excess_sharpe_10",
        primary_eval_ret_col="fwd_ret_10",
        primary_clf_pos="sp01_target_cont_long",
        primary_clf_neg="sp01_target_cont_short",
    ),
    "SP-02": SpecialistTaskSpec(
        specialist_id="SP-02",
        name="Mean Reversion ML V2",
        role="DIRECTIONAL",
        horizon_bars=5,
        feature_columns=SPECIALIST_FEATURES["SP-02"],
        reg_targets=["sp02_target_fwd_ret_5", "sp02_target_mae_long_5", "sp02_target_mae_short_5"],
        clf_targets=["sp02_target_rev_long", "sp02_target_rev_short"],
        primary_reg_target="sp02_target_fwd_ret_5",
        primary_eval_ret_col="fwd_ret_5",
        primary_clf_pos="sp02_target_rev_long",
        primary_clf_neg="sp02_target_rev_short",
    ),
    "SP-03": SpecialistTaskSpec(
        specialist_id="SP-03",
        name="Trend Following ML V2",
        role="DIRECTIONAL",
        horizon_bars=20,
        feature_columns=SPECIALIST_FEATURES["SP-03"],
        reg_targets=["sp03_target_trend_score_20", "sp03_target_fwd_ret_20"],
        clf_targets=["sp03_target_uptrend_persist", "sp03_target_downtrend_persist", "sp03_target_deterioration"],
        primary_reg_target="sp03_target_trend_score_20",
        primary_eval_ret_col="fwd_ret_20",
        primary_clf_pos="sp03_target_uptrend_persist",
        primary_clf_neg="sp03_target_downtrend_persist",
    ),
    "SP-04": SpecialistTaskSpec(
        specialist_id="SP-04",
        name="Breakout ML V2",
        role="DIRECTIONAL",
        horizon_bars=10,
        feature_columns=SPECIALIST_FEATURES["SP-04"],
        reg_targets=["sp04_target_fwd_ret_10", "sp04_target_mfe_long_10", "sp04_target_mae_long_10"],
        clf_targets=["sp04_target_brk_up_success", "sp04_target_brk_down_success", "sp04_target_false_brk_risk", "sp04_target_vol_expansion"],
        primary_reg_target="sp04_target_fwd_ret_10",
        primary_eval_ret_col="fwd_ret_10",
        primary_clf_pos="sp04_target_brk_up_success",
        primary_clf_neg="sp04_target_brk_down_success",
    ),
    "SP-05": SpecialistTaskSpec(
        specialist_id="SP-05",
        name="Conservative Risk ML V2",
        role="RISK_ONLY",
        horizon_bars=10,
        feature_columns=SPECIALIST_FEATURES["SP-05"],
        reg_targets=["sp05_target_downside_risk_10", "sp05_target_fwd_rv_10", "sp05_target_suitability"],
        clf_targets=["sp05_target_tail_loss_prob", "sp05_target_high_vol_prob"],
        primary_reg_target="sp05_target_downside_risk_10",
        primary_eval_ret_col="fwd_ret_10",
        primary_clf_pos="sp05_target_tail_loss_prob",
        primary_clf_neg=None,
    ),
}

SPECIALIST_DIRS = {
    "SP-01": "01_momentum",
    "SP-02": "02_mean_reversion",
    "SP-03": "03_trend_following",
    "SP-04": "04_breakout",
    "SP-05": "05_conservative",
}


@dataclass
class V2PredictionOutput:
    """Unified V2 Specialist Output Contract preserving native specialist predictions."""
    specialist_id: str
    model_version: str
    feature_version: str
    symbol: str
    timestamp: str
    role: str
    data_quality_status: str
    native_regression: dict[str, float]
    native_probabilities: dict[str, float]
    directional_score: float       # [-1, +1] for SP-01..04; strictly 0.0 for SP-05
    expected_return: float | None  # Expected forward return for SP-01..04; None for SP-05
    confidence: float              # Calibrated [0, 1] confidence / certainty
    risk_estimate: float           # Predicted downside risk / volatility
    uncertainty: float             # Prediction entropy / dispersion
    trade_suitability: float       # [0, 1] suitability (1.0 default or SP-05 predicted suitability)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

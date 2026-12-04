"""Constrained Meta-RL Policy Adapter (H5.3)."""
from __future__ import annotations

import math
from typing import Any, Callable

from integration.orchestration.contracts import MarketStateSnapshot, MetaPolicyRecommendation
from meta_rl.experts.schemas import ACTION_SPACE_MAPPING

VALID_POLICY_STRATEGIES = set(ACTION_SPACE_MAPPING.values())


class MetaPolicyAdapter:
    """Queries and strictly validates Meta-RL MaskablePPO strategy recommendations."""

    def __init__(
        self,
        policy_fn: Callable[[MarketStateSnapshot], dict[str, Any]] | None = None,
        policy_version: str = "ppo_selector_hybrid_v1",
    ) -> None:
        self.policy_fn = policy_fn
        self.policy_version = policy_version

    def recommend(self, state: MarketStateSnapshot) -> MetaPolicyRecommendation:
        if state.data_freshness in ("UNAVAILABLE", "INVALID", "STALE"):
            return MetaPolicyRecommendation(
                policy_version=self.policy_version,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason=f"MARKET_STATE_{state.data_freshness}",
                valid=False,
                validation_errors=[f"MARKET_STATE_{state.data_freshness}"],
            )

        if self.policy_fn is None:
            return MetaPolicyRecommendation(
                policy_version=self.policy_version,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason="META_RL_UNAVAILABLE",
                valid=False,
                validation_errors=["META_RL_POLICY_NOT_CONFIGURED"],
            )

        try:
            raw = self.policy_fn(state)
        except TimeoutError:
            return MetaPolicyRecommendation(
                policy_version=self.policy_version,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason="META_RL_TIMEOUT",
                valid=False,
                validation_errors=["META_RL_INFERENCE_TIMEOUT"],
            )
        except Exception as exc:
            return MetaPolicyRecommendation(
                policy_version=self.policy_version,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason="META_RL_ERROR",
                valid=False,
                validation_errors=[f"META_RL_EXCEPTION:{type(exc).__name__}"],
            )

        return self.validate_raw_output(raw)

    def validate_raw_output(self, raw: dict[str, Any]) -> MetaPolicyRecommendation:
        errors: list[str] = []
        if not isinstance(raw, dict):
            return MetaPolicyRecommendation(
                policy_version=self.policy_version,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason="INVALID_POLICY_OUTPUT",
                valid=False,
                validation_errors=["POLICY_OUTPUT_NOT_DICT"],
            )

        obs_dim = raw.get("observation_dim", 104)
        act_size = raw.get("action_space_size", 9)
        if obs_dim != 104:
            errors.append(f"INCOMPATIBLE_OBS_DIM:{obs_dim}")
        if act_size != 9:
            errors.append(f"INCOMPATIBLE_ACTION_SPACE:{act_size}")

        probs = raw.get("selection_probabilities")
        if not isinstance(probs, dict) or not probs:
            errors.append("MISSING_SELECTION_PROBABILITIES")
            probs = {}

        cleaned: dict[str, float] = {}
        total = 0.0
        for k, v in probs.items():
            if k not in VALID_POLICY_STRATEGIES:
                errors.append(f"UNKNOWN_STRATEGY:{k}")
                continue
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0 or float(v) > 1.0:
                errors.append(f"INVALID_WEIGHT:{k}={v}")
                continue
            cleaned[k] = float(v)
            total += float(v)

        if cleaned and not (0.95 <= total <= 1.05):
            errors.append(f"WEIGHTS_NOT_NORMALIZED:{total:.4f}")

        sel = raw.get("selected_expert")
        if sel is not None and sel not in VALID_POLICY_STRATEGIES:
            errors.append(f"INVALID_SELECTED_EXPERT:{sel}")

        if errors:
            return MetaPolicyRecommendation(
                policy_version=str(raw.get("policy_version", self.policy_version)),
                observation_dim=obs_dim if isinstance(obs_dim, int) else None,
                action_space_size=act_size if isinstance(act_size, int) else 9,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason="INVALID_POLICY_RECOMMENDATION",
                valid=False,
                validation_errors=errors,
            )

        no_trade_p = cleaned.get("NO_TRADE")
        strat_weights = {k: v for k, v in cleaned.items() if k != "NO_TRADE"}
        return MetaPolicyRecommendation(
            policy_version=str(raw.get("policy_version", self.policy_version)),
            observation_dim=104,
            action_space_size=9,
            recommended_strategy=sel,
            strategy_weights=strat_weights,
            no_trade_prob=no_trade_p,
            used_meta_rl=True,
            fallback_used=False,
            fallback_reason=None,
            valid=True,
            validation_errors=[],
        )

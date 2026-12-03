"""Normalized, risk-aware sequential portfolio reward function (zero double-counting)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class RewardConfig:
    w_return: float = 100.0          # scale log return to percentage points (~[-10, +10])
    w_dd: float = 50.0               # incremental drawdown increase penalty
    w_turnover: float = 0.0          # 0.0 by default because net_log_return ALREADY deducts execution costs!
    w_risk_reject: float = 0.05      # small penalty when selector proposes a risk-rejected trade
    clip_reward: float = 15.0

    def to_dict(self):
        return asdict(self)


def compute_step_reward(
    prev_equity: float,
    new_equity: float,
    prev_drawdown: float,
    new_drawdown: float,
    turnover: float,
    risk_rejected: bool,
    cfg: RewardConfig,
) -> tuple[float, dict[str, float]]:
    if prev_equity <= 1e-9 or new_equity <= 1e-9:
        return -cfg.clip_reward, {"r_ret": -cfg.clip_reward, "r_dd": 0.0, "r_turn": 0.0, "r_risk": 0.0}

    net_log_ret = math.log(new_equity / prev_equity)
    inc_dd = max(0.0, new_drawdown - prev_drawdown)

    c_ret = cfg.w_return * net_log_ret
    c_dd = -cfg.w_dd * inc_dd
    c_turn = -cfg.w_turnover * turnover
    c_risk = -cfg.w_risk_reject if risk_rejected else 0.0

    total = max(-cfg.clip_reward, min(cfg.clip_reward, c_ret + c_dd + c_turn + c_risk))
    return float(total), {
        "r_ret": float(c_ret),
        "r_dd": float(c_dd),
        "r_turn": float(c_turn),
        "r_risk": float(c_risk),
    }

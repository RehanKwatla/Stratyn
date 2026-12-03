"""Phase 12: Standalone Fail-Closed Hybrid Selector Inference Interface."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO

from meta_rl.data.oof_experience_generator import CONTEXT_FEATURES
from meta_rl.environment.risk_controller import DeterministicRiskController, RiskConfig
from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER
from meta_rl.experts.adapter_registry import ExpertRegistry
from meta_rl.experts.ml_v2_adapters import _ensure_ohlcv_columns
from meta_rl.experts.schemas import ACTION_SPACE_MAPPING
from trained_agents_v2.common.features import build_all_v2_features, build_benchmark_context_features

ROOT = Path(__file__).resolve().parents[2]
FINAL_MODEL_DIR = ROOT / "meta_rl" / "models" / "final"


class HybridSelectorPredictor:
    """Loads frozen specialist adapters + trained MaskablePPO selector and passes proposals through RiskController."""

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = model_dir or FINAL_MODEL_DIR
        self.cfg = json.loads((self.model_dir / "frozen_selector_config.json").read_text(encoding="utf-8"))
        ckpt_filename = self.cfg.get("checkpoint_filename", "ppo_selector_ml_only_diagnostic.zip")
        ckpt_path = self.model_dir / ckpt_filename
        scaler_path = self.model_dir / "context_scaler.json"

        actual_ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        actual_scaler_sha = hashlib.sha256(scaler_path.read_bytes()).hexdigest()
        if actual_ckpt_sha != self.cfg["checkpoint_sha256"]:
            raise RuntimeError("PPO checkpoint SHA-256 mismatch!")
        if actual_scaler_sha != self.cfg["scaler_sha256"]:
            raise RuntimeError("Context scaler SHA-256 mismatch!")

        self.ppo = MaskablePPO.load(ckpt_path, device="cpu")
        self.scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
        self.registry = ExpertRegistry()
        self.reg_status = self.registry.verify_all()
        self.risk_ctrl = DeterministicRiskController(RiskConfig())

    def predict(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        bench_df: pd.DataFrame,
        portfolio_state: dict[str, float] | None = None,
        prev_action: int = 8,
    ) -> dict[str, Any]:
        ps = portfolio_state or {}
        pos_w = float(ps.get("position_weight", 0.0))
        unr_pnl = float(ps.get("unrealized_pnl", 0.0))
        hold_bars = int(ps.get("holding_bars", 0))
        p_dd = float(ps.get("portfolio_drawdown", 0.0))
        cash_frac = float(ps.get("cash_fraction", 1.0))
        pos_state = 1 if pos_w > 1e-6 else 0

        if stock_df is None or len(stock_df) < 310 or bench_df is None or len(bench_df) < 310:
            return {
                "timestamp": "",
                "symbol": symbol,
                "selected_expert": "NO_TRADE",
                "final_action": "NO_NEW_ORDER",
                "validation_status": "INVALID_INSUFFICIENT_HISTORY",
            }

        # Normalize aliases if needed
        s = _ensure_ohlcv_columns(stock_df)
        s.columns = [c.lower() for c in s.columns]
        if "date" not in s.columns:
            s["date"] = s.index
        s["date"] = pd.to_datetime(s["date"]).dt.normalize()
        s = s.sort_values("date").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "volume"):
            if f"adj_{col}" not in s.columns and col in s.columns:
                if col == "volume":
                    s["adj_volume"] = s["volume"]
                else:
                    s[f"adj_{col}"] = s[col] * (s.get("adj_close", s["close"]) / s["close"])
        if "adj_close" not in s.columns:
            s["adj_close"] = s["close"]

        b = _ensure_ohlcv_columns(bench_df)
        b.columns = [c.lower() for c in b.columns]
        if "date" in b.columns:
            b = b.set_index(pd.to_datetime(b["date"]).dt.normalize())
        else:
            b.index = pd.to_datetime(b.index).normalize()
        if "adj_close" not in b.columns:
            b["adj_close"] = b["close"]
        if "adj_open" not in b.columns:
            b["adj_open"] = b["open"] * (b["adj_close"] / b["close"])

        feats = build_all_v2_features(s, build_benchmark_context_features(b))
        last = feats.iloc[-1]
        ts = str(pd.Timestamp(last["date"]).date())

        # Run all 8 directional adapters + SP-05 risk adapter
        dir_outs = {eid: adp.predict(symbol, stock_df, bench_df, position_state=pos_state) for eid, adp in self.registry.directional_adapters.items()}
        sp05_out = self.registry.risk_adapter.predict_risk(symbol, stock_df, bench_df)

        # Build exact scaled observation matching HybridStrategySelectorEnv
        raw_ctx = np.asarray([float(last[c]) for c in CONTEXT_FEATURES], dtype=np.float32)
        med = np.asarray(self.scaler["med"], dtype=np.float32)
        mean = np.asarray(self.scaler["mean"], dtype=np.float32)
        std = np.asarray(self.scaler["std"], dtype=np.float32)
        ctx_scaled = np.clip((np.where(np.isfinite(raw_ctx), raw_ctx, med) - mean) / std, -5.0, 5.0).tolist()

        md, vd = str(last["regime_mkt_dir"]), str(last["regime_vol"])
        reg_vals = [
            float(md == "Bullish"), float(md == "Bearish"), float(md == "Sideways"), float(md == "Transition"),
            float(vd == "Low"), float(vd == "Medium"), float(vd == "High"),
        ]
        port_vals = [
            pos_w, float(np.clip(unr_pnl * 10.0, -5.0, 5.0)), float(min(hold_bars, 60) / 60.0),
            float(np.clip(p_dd * 10.0, 0.0, 5.0)), cash_frac, float(prev_action / 8.0),
        ]

        exp_vals = []
        mask = np.zeros(9, dtype=bool)
        for idx, k in enumerate(EXPERT_KEYS_ORDER):
            eid = k.upper().replace("_", "-")
            o = dir_outs[eid]
            mask[idx] = bool(o.validity)
            if o.validity:
                exp_vals += [
                    1.0, float(o.directional_score or 0.0),
                    float(np.clip((o.expected_return or 0.0) * 10.0, -5.0, 5.0)),
                    float(o.direction), 0.0,
                    float(o.confidence or 0.0), float(o.uncertainty or 1.0),
                ]
            else:
                exp_vals += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        mask[8] = True

        if sp05_out.validity:
            sp5_vals = [
                1.0, float(np.clip((sp05_out.downside_risk or 0.05) * 10.0, 0.0, 5.0)),
                float(np.clip(sp05_out.volatility_forecast or 0.25, 0.0, 3.0)),
                float(sp05_out.tail_loss_prob or 0.5), float(sp05_out.high_vol_prob or 0.5),
                float(sp05_out.uncertainty or 1.0), float(sp05_out.trade_suitability or 0.5),
            ]
        else:
            sp5_vals = [0.0, 0.5, 0.25, 0.5, 0.5, 1.0, 0.5]

        obs = np.clip(np.nan_to_num(np.asarray(ctx_scaled + reg_vals + port_vals + exp_vals + sp5_vals, dtype=np.float32), 0.0), -10.0, 10.0)

        # Get PPO probabilities + masked action
        obs_t = self.ppo.policy.obs_to_tensor(obs[None, :])[0]
        dist = self.ppo.policy.get_distribution(obs_t, action_masks=mask[None, :])
        probs = dist.distribution.probs.detach().cpu().numpy()[0]
        act_idx, _ = self.ppo.predict(obs, action_masks=mask, deterministic=True)
        act_idx = int(act_idx)
        sel_name = ACTION_SPACE_MAPPING[act_idx]

        if act_idx == 8:
            prop_dir, prop_act, prop_conf, prop_w = 0, "NO_TRADE", 1.0, pos_w
        else:
            eo = dir_outs[sel_name]
            prop_dir = eo.direction
            prop_act = eo.proposed_action
            prop_conf = float(eo.confidence or 0.5)
            prop_w = self.risk_ctrl.cfg.max_position_weight * max(0.35, prop_conf) if prop_dir > 0 else 0.0

        rdec = self.risk_ctrl.evaluate(
            proposed_direction=prop_dir,
            proposed_weight=prop_w,
            current_weight=pos_w,
            unrealized_pnl_pct=unr_pnl,
            holding_bars=hold_bars,
            portfolio_drawdown=p_dd,
            market_bench_dd_60=float(last["bench_dd_60"]) if np.isfinite(last["bench_dd_60"]) else 0.0,
            market_data_valid=True,
        )

        if rdec.action_taken == "FORCED_EXIT" or (rdec.approved and rdec.approved_target_weight < pos_w - 1e-4):
            final_act = "EXIT"
        elif rdec.approved and rdec.approved_target_weight > pos_w + 1e-4:
            final_act = "BUY"
        elif act_idx == 8:
            final_act = "NO_TRADE"
        else:
            final_act = "HOLD"

        return {
            "timestamp": ts,
            "symbol": symbol,
            "mode": self.cfg["mode"],
            "selected_expert": sel_name,
            "selection_probabilities": {ACTION_SPACE_MAPPING[i]: round(float(probs[i]), 6) for i in range(9)},
            "sp05_risk_context": sp05_out.to_dict(),
            "expert_action": prop_act,
            "expert_confidence": prop_conf,
            "risk_status": rdec.action_taken,
            "risk_controller_decision": {"approved": rdec.approved, "target_weight": rdec.approved_target_weight, "reasons": rdec.reasons},
            "final_action": final_act,
            "validation_status": "VALID",
            "ppo_checkpoint_sha256": self.cfg["checkpoint_sha256"],
            "ml_v2_hashes_verified": self.reg_status["ml_v2_ready"],
            "quant_ready": self.reg_status["quant_ready"],
        }

"""Comprehensive Unit & Integration Tests for STRATYN Meta-RL Selector Infrastructure."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO

from meta_rl.data.dataset_validator import validate_experience_dataset
from meta_rl.data.oof_experience_generator import CONTEXT_FEATURES
from meta_rl.environment.execution_engine import DeliveryExecutionEngine
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.environment.reward_function import RewardConfig, compute_step_reward
from meta_rl.environment.risk_controller import DeterministicRiskController, RiskConfig
from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER, HybridStrategySelectorEnv
from meta_rl.experts.adapter_registry import ExpertRegistry
from meta_rl.experts.quant_adapters import (
    EXPECTED_QUANT_STRATEGY_HASHES,
    AuthenticQuantAdapter,
    load_authentic_quant_risk_controller,
    verify_quant_layer_artifacts,
)
from meta_rl.inference.predictor import HybridSelectorPredictor
from meta_rl.training.run_hybrid_retrain_pipeline import check_hybrid_readiness

ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_experience_df(n_days: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-01", periods=n_days)
    rows = []
    for sym in ("SYM_A", "SYM_B"):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n_days)))
        for t in range(n_days - 2):
            r = {
                "symbol": sym,
                "date": dates[t],
                "adj_open": float(px[t] * 0.999),
                "adj_close": float(px[t]),
                "next_open": float(px[t + 1] * 0.999),
                "next2_open": float(px[t + 2] * 0.999),
                "exec_ret_1d": float(px[t + 2] / px[t + 1] - 1.0),
                "is_zero_volume": False,
                "regime_mkt_dir": "Bullish" if t % 2 == 0 else "Sideways",
                "regime_vol": "Low",
                "meta_split": "train",
            }
            for c in CONTEXT_FEATURES:
                r[c] = float(rng.normal(0, 0.2))
            for q in ("qp_01", "qp_02", "qp_03", "qp_04"):
                r[f"{q}_valid"] = False
                r[f"{q}_dir_score"] = 0.0
                r[f"{q}_confidence"] = 0.0
                r[f"{q}_expected_return"] = 0.0
                r[f"{q}_uncertainty"] = 1.0
                r[f"{q}_proposed_dir"] = 0
            for s in ("sp_01", "sp_02", "sp_03", "sp_04"):
                r[f"{s}_valid"] = True
                r[f"{s}_dir_score"] = float(rng.uniform(-0.3, 0.4))
                r[f"{s}_confidence"] = 0.65
                r[f"{s}_expected_return"] = 0.01
                r[f"{s}_uncertainty"] = 0.5
                r[f"{s}_proposed_dir"] = 1 if r[f"{s}_dir_score"] > 0 else -1
                r[f"causal_trail_ret_20_{s}"] = 0.001
            r["sp_05_valid"] = True
            r["sp_05_downside_risk"] = 0.03
            r["sp_05_volatility_forecast"] = 0.20
            r["sp_05_tail_loss_prob"] = 0.15
            r["sp_05_high_vol_prob"] = 0.10
            r["sp_05_uncertainty"] = 0.4
            r["sp_05_trade_suitability"] = 0.80
            rows.append(r)
    return pd.DataFrame(rows)


class TestExpertsAndAdapters(unittest.TestCase):
    def test_registry_and_sp05_separation(self):
        reg = ExpertRegistry()
        st = reg.verify_all()
        self.assertTrue(st["ml_v2_ready"])
        self.assertTrue(st["quant_ready"])

        panel = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "v2_panel_master.parquet")
        bench = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        sym_df = panel[panel["symbol"] == "RELIANCE"].sort_values("date").iloc[-400:].copy()

        # Authentic Quant adapters emit valid directional signals
        for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
            qo = reg.directional_adapters[qid].predict("RELIANCE", sym_df, bench)
            self.assertTrue(qo.validity, f"{qid} returned invalid: {qo.error}")
            self.assertIn(qo.proposed_action, ("BUY", "SELL", "HOLD", "EXIT"))

        # Authentic Quant RiskController wired into DeterministicRiskController
        rc = DeterministicRiskController(RiskConfig())
        self.assertTrue(rc.using_authentic_quant_risk)

        # ML V2 adapters valid
        s2 = reg.directional_adapters["SP-02"].predict("RELIANCE", sym_df, bench)
        self.assertTrue(s2.validity)
        self.assertIn(s2.proposed_action, ("BUY", "SELL", "HOLD", "EXIT"))

        # SP-05 strictly risk context (never directional)
        r5 = reg.risk_adapter.predict_risk("RELIANCE", sym_df, bench)
        self.assertTrue(r5.validity)
        self.assertFalse(hasattr(r5, "proposed_action"))
        self.assertFalse(hasattr(r5, "directional_score"))


class TestPortfolioExecutionRiskReward(unittest.TestCase):
    def test_portfolio_and_execution_costs(self):
        p = PortfolioState(initial_capital=100_000.0, cash=100_000.0)
        ex = DeliveryExecutionEngine(oneway_cost_bps=15.0)
        res = ex.execute_target_weight(p, target_weight=0.50, fill_price=100.0)
        self.assertTrue(res.executed)
        self.assertEqual(res.side, "BUY")
        self.assertAlmostEqual(res.cost_paid, 50_000.0 * 0.0015, places=4)
        self.assertAlmostEqual(p.cash + p.shares * 100.0, 100_000.0 - res.cost_paid, places=4)

        # Zero volume suspended bar blocks execution
        res_susp = ex.execute_target_weight(p, target_weight=0.90, fill_price=100.0, is_zero_volume=True)
        self.assertFalse(res_susp.executed)
        self.assertEqual(res_susp.reason, "ZERO_VOLUME_SUSPENDED")

    def test_deterministic_risk_controller(self):
        rc = DeterministicRiskController(RiskConfig(max_position_weight=0.80, position_stop_loss=0.05, halt_drawdown=0.10))
        # Modify/cap oversized entry
        d_cap = rc.evaluate(1, 0.95, 0.0, 0.0, 0, 0.0, 0.0, True)
        self.assertEqual(d_cap.action_taken, "MODIFIED")
        self.assertAlmostEqual(d_cap.approved_target_weight, 0.80)
        # Reject on drawdown halt
        d_halt = rc.evaluate(1, 0.50, 0.0, 0.0, 0, 0.12, 0.0, True)
        self.assertEqual(d_halt.action_taken, "REJECTED")
        self.assertEqual(d_halt.approved_target_weight, 0.0)
        # Forced exit on stop loss even when proposed_direction == 0 (NO_TRADE)
        d_sl = rc.evaluate(0, 0.50, 0.50, -0.06, 3, 0.03, 0.0, True)
        self.assertEqual(d_sl.action_taken, "FORCED_EXIT")
        self.assertEqual(d_sl.approved_target_weight, 0.0)
        # Fail closed on NaN
        d_nan = rc.evaluate(1, float("nan"), 0.0, 0.0, 0, 0.0, 0.0, True)
        self.assertEqual(d_nan.action_taken, "REJECTED")


class TestGymnasiumEnvironment(unittest.TestCase):
    def test_env_checker_masking_and_switching_rules(self):
        df = _make_synthetic_experience_df(160)
        env = HybridStrategySelectorEnv(df=df, split_name="train", episode_length=40)
        check_env(env, skip_render_check=True)

        obs1, _ = env.reset(seed=77, options={"symbol": "SYM_A"})
        mask = env.action_masks()
        # Quant 0..3 masked False, ML 4..7 True, NO_TRADE 8 True
        self.assertFalse(any(mask[:4]))
        self.assertTrue(all(mask[4:]))

        # Deterministic replay with same seed
        obs1_b, _ = env.reset(seed=77, options={"symbol": "SYM_A"})
        np.testing.assert_array_equal(obs1, obs1_b)

        # NO_TRADE preserves existing position (never forces liquidation)
        env.reset(seed=77, options={"symbol": "SYM_A"})
        env.portfolio.shares = 100.0
        env.portfolio.avg_entry_price = 100.0
        env.portfolio.cash = 90_000.0
        _, _, _, _, info_nt = env.step(8)
        self.assertEqual(info_nt["executed_side"], "NONE")
        self.assertGreater(env.portfolio.shares, 0.0)


class TestStandalonePredictorAndFrozenArtifacts(unittest.TestCase):
    def test_predictor_determinism_fail_closed_and_masks(self):
        final_dir = ROOT / "meta_rl" / "models" / "final"
        if not (final_dir / "frozen_selector_config.json").exists():
            self.skipTest("Frozen PPO checkpoint not yet created")

        pred = HybridSelectorPredictor(final_dir)
        self.assertTrue(pred.reg_status["ml_v2_ready"])
        self.assertTrue(pred.reg_status["quant_ready"])
        self.assertTrue(pred.risk_ctrl.using_authentic_quant_risk)

        panel = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "v2_panel_master.parquet")
        bench = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        sym_df = panel[panel["symbol"] == "RELIANCE"].sort_values("date").iloc[-400:].copy()

        # Insufficient history fails closed
        short_out = pred.predict("RELIANCE", sym_df.iloc[-50:], bench)
        self.assertEqual(short_out["validation_status"], "INVALID_INSUFFICIENT_HISTORY")
        self.assertEqual(short_out["selected_expert"], "NO_TRADE")

        # Valid prediction: deterministic across repeated calls and valid action space
        out1 = pred.predict("RELIANCE", sym_df, bench)
        out2 = pred.predict("RELIANCE", sym_df, bench)
        self.assertEqual(out1["validation_status"], "VALID")
        self.assertEqual(out1["selected_expert"], out2["selected_expert"])
        self.assertEqual(out1["final_action"], out2["final_action"])
        self.assertEqual(out1["selection_probabilities"], out2["selection_probabilities"])
        self.assertTrue(out1["quant_ready"])
        self.assertTrue(out1["ml_v2_hashes_verified"])
        self.assertIn(out1["selected_expert"], ("QP-01", "QP-02", "QP-03", "QP-04", "SP-01", "SP-02", "SP-03", "SP-04", "NO_TRADE"))
        self.assertNotIn("proposed_action", out1["sp05_risk_context"])


class TestMLV2AndDiagnosticCheckpointAudit(unittest.TestCase):
    def test_ml_v2_hashes_oof_provenance_and_diagnostic_ppo_audit(self):
        reg = ExpertRegistry()
        st = reg.verify_all()
        self.assertTrue(st["ml_v2_ready"])
        for sid in ("SP-01", "SP-02", "SP-03", "SP-04"):
            info = st["directional"][sid]
            self.assertTrue(info["all_hashes_verified"])
            self.assertTrue(info["details"]["preprocessing"]["match"])
            self.assertIsNotNone(reg.directional_adapters[sid].model.preprocessor)
            self.assertEqual(reg.directional_adapters[sid].model.config.get("seq_len", 30), 30)
        self.assertTrue(st["risk"]["all_hashes_verified"])

        # Audit existing experience dataset provenance without overwriting
        exp_path = ROOT / "data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        rep_mode = None
        if exp_path.exists():
            rep = validate_experience_dataset(exp_path, write_report=False)
            self.assertTrue(rep["all_passed"])
            rep_mode = rep["mode"]
            self.assertIn(rep_mode, ("ML_ONLY_DIAGNOSTIC", "FULL_HYBRID"))

        # Audit current frozen PPO checkpoint across real validation rows
        final_dir = ROOT / "meta_rl" / "models" / "final"
        cfg_p = final_dir / "frozen_selector_config.json"
        if cfg_p.exists() and exp_path.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            ckpt_p = final_dir / cfg.get("checkpoint_filename", "ppo_selector_ml_only_diagnostic.zip")
            scaler_p = final_dir / "context_scaler.json"
            self.assertEqual(hashlib.sha256(ckpt_p.read_bytes()).hexdigest(), cfg["checkpoint_sha256"])
            self.assertEqual(hashlib.sha256(scaler_p.read_bytes()).hexdigest(), cfg["scaler_sha256"])
            scaler = json.loads(scaler_p.read_text(encoding="utf-8"))
            df = pd.read_parquet(exp_path)
            env = HybridStrategySelectorEnv(df=df, split_name="val", episode_length=30, context_scaler=scaler)
            ppo = MaskablePPO.load(ckpt_p, device="cpu")
            obs, _ = env.reset(seed=123, options={"symbol": "RELIANCE"})
            for _ in range(10):
                mask = env.action_masks()
                if rep_mode == "FULL_HYBRID":
                    self.assertTrue(all(mask))
                else:
                    self.assertFalse(any(mask[:4]))
                    self.assertTrue(all(mask[4:]))
                act1, _ = ppo.predict(obs, action_masks=mask, deterministic=True)
                act2, _ = ppo.predict(obs, action_masks=mask, deterministic=True)
                self.assertEqual(int(act1), int(act2))
                obs, _, term, trunc, _ = env.step(int(act1))
                if term or trunc:
                    break


class TestHybridContractWithMockQuant(unittest.TestCase):
    def test_quant_authenticity_hashes_and_synthetic_9_action_hybrid_contract(self):
        # 1. Verify authentic Quant artifacts & canonicalized SHA-256 hashes pass
        q_art = verify_quant_layer_artifacts()
        self.assertTrue(q_art["authentic_ready"], f"Quant artifact verification failed: {q_art}")
        self.assertTrue(q_art["accepted_policy_match"])
        self.assertTrue(all(q_art["strategy_canonical_hash_matches"].values()))
        rk_ok, rk_cls, rk_reason = load_authentic_quant_risk_controller()
        self.assertTrue(rk_ok, rk_reason)
        self.assertIsNotNone(rk_cls)
        self.assertEqual(set(EXPECTED_QUANT_STRATEGY_HASHES.keys()), {"QP-01", "QP-02", "QP-03", "QP-04"})

        # 2. Pipeline readiness gate unblocked with authentic Quant + ML V2
        readiness = check_hybrid_readiness()
        self.assertTrue(readiness["ml_v2_ready"])
        self.assertTrue(readiness["full_hybrid_unblocked"])

        # 3. Synthetic 9-action environment contract check (does NOT touch quant_layer/)
        df = _make_synthetic_experience_df(160)
        for q in ("qp_01", "qp_02", "qp_03", "qp_04"):
            df[f"{q}_valid"] = True
            df[f"{q}_dir_score"] = 0.45
            df[f"{q}_confidence"] = 0.75
            df[f"{q}_expected_return"] = 0.012
            df[f"{q}_uncertainty"] = 0.25
            df[f"{q}_proposed_dir"] = np.int8(1)
            df[f"{q}_provenance"] = "synthetic_test_only"

        env = HybridStrategySelectorEnv(df=df, split_name="train", episode_length=40)
        check_env(env, skip_render_check=True)
        env.reset(seed=7, options={"symbol": "SYM_A"})
        mask = env.action_masks()
        self.assertEqual(len(mask), 9)
        self.assertTrue(all(mask))
        # Step Quant action 0, ML action 5, NO_TRADE action 8
        for a in (0, 5, 8):
            obs, rew, _, _, info = env.step(a)
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertTrue(np.isfinite(rew))
            self.assertEqual(info["action"], a)


def run_suite():
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(__import__(__name__, fromlist=["*"]))
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    run_suite()

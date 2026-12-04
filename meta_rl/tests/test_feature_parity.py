"""Phase B1: Training-Serving Feature Parity Tests for `causal_trail_ret_20`."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from meta_rl.data.oof_experience_generator import (
    compute_causal_trail_ret_20_at_last,
    compute_causal_trail_ret_20_series,
)
from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER, HybridStrategySelectorEnv, build_observation_schema
from meta_rl.inference.predictor import HybridSelectorPredictor

ROOT = Path(__file__).resolve().parents[2]


class TestCausalTrailRet20Parity(unittest.TestCase):
    def test_observation_schema_indices_104(self):
        schema = build_observation_schema()
        self.assertEqual(len(schema), 104)
        expected_indices = [45, 52, 59, 66, 73, 80, 87, 94]
        actual_indices = [schema.index(f"{k}_trail_ret_20") for k in EXPERT_KEYS_ORDER]
        self.assertEqual(actual_indices, expected_indices)

    def test_A_identical_historical_inputs_and_df_parity(self):
        rng = np.random.default_rng(7)
        n = 60
        ao = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=n))
        dirs = rng.choice([-1, 0, 1], size=n)
        s_ao = pd.Series(ao)
        exec_ret = (s_ao.shift(-2) / s_ao.shift(-1) - 1.0).clip(-0.30, 0.30)
        series_vals = compute_causal_trail_ret_20_series(dirs, exec_ret)
        for t in range(6, n):
            at_t = compute_causal_trail_ret_20_at_last(ao[: t + 1], dirs[: t + 1])
            self.assertAlmostEqual(at_t, float(series_vals.iloc[t]), places=6)

    def test_B_minimum_history_boundaries(self):
        ao = np.linspace(100.0, 150.0, 30)
        dirs = np.ones(30, dtype=int)
        # 0, 1, 4, 5 historical obs before t (lengths 1, 2, 5, 6) -> < min_periods(5)+lag(2)=7 -> 0.0
        for length in (1, 2, 5, 6):
            self.assertEqual(compute_causal_trail_ret_20_at_last(ao[:length], dirs[:length]), 0.0)
        # 6 historical obs before t (length 7) -> first non-zero window (5 returns)
        v7 = compute_causal_trail_ret_20_at_last(ao[:7], dirs[:7])
        self.assertGreater(v7, 0.0)
        # 19, 20, >20 historical obs (lengths 20, 21, 25)
        for length in (20, 21, 25):
            v = compute_causal_trail_ret_20_at_last(ao[:length], dirs[:length])
            self.assertTrue(np.isfinite(v) and v > 0.0)

    def test_C_symbol_isolation(self):
        ao_a = np.linspace(100.0, 140.0, 25)
        ao_b = np.linspace(200.0, 140.0, 25)
        dirs = np.ones(25)
        df = pd.DataFrame({
            "symbol": ["SYM_A"] * 25 + ["SYM_B"] * 25,
            "exec_ret_1d": np.concatenate([
                (pd.Series(ao_a).shift(-2) / pd.Series(ao_a).shift(-1) - 1.0).to_numpy(),
                (pd.Series(ao_b).shift(-2) / pd.Series(ao_b).shift(-1) - 1.0).to_numpy(),
            ]),
            "dir": np.concatenate([dirs, dirs]),
        })
        res = df.groupby("symbol", sort=False).apply(
            lambda g: compute_causal_trail_ret_20_series(g["dir"], g["exec_ret_1d"]),
            include_groups=False,
        ).reset_index(level=0, drop=True)
        # SYM_B's first 6 rows must be 0.0 (no bleed from SYM_A)
        self.assertTrue(np.all(res.iloc[25:31].to_numpy() == 0.0))
        self.assertGreater(float(res.iloc[24]), 0.0)
        self.assertLess(float(res.iloc[49]), 0.0)

    def test_D_specialist_isolation(self):
        ao = np.linspace(100.0, 140.0, 30)
        v_long = compute_causal_trail_ret_20_at_last(ao, np.ones(30))
        v_flat = compute_causal_trail_ret_20_at_last(ao, np.zeros(30))
        self.assertGreater(v_long, 0.0)
        self.assertEqual(v_flat, 0.0)

    def test_E_future_data_leakage_guard(self):
        ao = np.linspace(100.0, 140.0, 30)
        dirs = np.ones(30)
        s_ao = pd.Series(ao)
        exec_ret = (s_ao.shift(-2) / s_ao.shift(-1) - 1.0).clip(-0.30, 0.30)
        val_t20 = float(compute_causal_trail_ret_20_series(dirs, exec_ret).iloc[20])

        # Corrupt strictly future prices (> t=20)
        ao_corrupt = ao.copy()
        ao_corrupt[21:] = 9999.0
        s_c = pd.Series(ao_corrupt)
        exec_c = (s_c.shift(-2) / s_c.shift(-1) - 1.0).clip(-0.30, 0.30)
        val_t20_corrupt = float(compute_causal_trail_ret_20_series(dirs, exec_c).iloc[20])
        self.assertEqual(val_t20, val_t20_corrupt)

    def test_F_timestamp_ordering_and_duplicates(self):
        panel = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "v2_panel_master.parquet")
        bench = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        sym_df = panel[panel["symbol"] == "RELIANCE"].sort_values("date").iloc[-350:].copy()
        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")

        out_clean = pred.predict("RELIANCE", sym_df, bench)
        # Shuffle + duplicate last row
        shuffled = pd.concat([sym_df.sample(frac=1.0, random_state=99), sym_df.iloc[[-1]]], ignore_index=True)
        out_dirty = pred.predict("RELIANCE", shuffled, bench)
        self.assertEqual(out_clean["selected_expert"], out_dirty["selected_expert"])
        self.assertEqual(out_clean["selection_probabilities"], out_dirty["selection_probabilities"])

    def test_G_nan_and_nonfinite_returns(self):
        ao = np.array([100.0] * 10 + [np.nan, -5.0, np.inf] + [110.0] * 17)
        dirs = np.array([1.0] * 15 + [np.nan] * 5 + [1.0] * 10)
        val = compute_causal_trail_ret_20_at_last(ao, dirs)
        self.assertTrue(np.isfinite(val))

    def test_H_and_I_predictor_vs_env_parity_and_determinism(self):
        exp_path = ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        panel = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "v2_panel_master.parquet")
        bench = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        exp_df = pd.read_parquet(exp_path)

        # Pick a test-split date (>=30 bars into test so all 20 trailing bars use frozen V2 checkpoints)
        rel_exp = exp_df[(exp_df["symbol"] == "RELIANCE") & (exp_df["meta_split"] == "test")].sort_values("date")
        target_date = pd.Timestamp(rel_exp["date"].iloc[30])
        sym_hist = panel[(panel["symbol"] == "RELIANCE") & (panel["date"] <= target_date)].sort_values("date").copy()

        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        out1 = pred.predict("RELIANCE", sym_hist, bench)
        out2 = pred.predict("RELIANCE", sym_hist, bench)
        self.assertEqual(out1["selection_probabilities"], out2["selection_probabilities"])

        # Compare trailing return computed by predictor against hybrid_experience_eval30.parquet
        from meta_rl.experts.ml_v2_adapters import _ensure_ohlcv_columns
        s_norm = _ensure_ohlcv_columns(sym_hist).sort_values("date").reset_index(drop=True)
        b_norm = _ensure_ohlcv_columns(bench.loc[:target_date]).copy()
        from trained_agents_v2.common.features import build_all_v2_features, build_benchmark_context_features
        feats = build_all_v2_features(s_norm, build_benchmark_context_features(b_norm))
        dir_outs = {eid: adp.predict("RELIANCE", s_norm, b_norm) for eid, adp in pred.registry.directional_adapters.items()}
        trails = pred._compute_causal_trail_rets("RELIANCE", s_norm, feats, dir_outs)

        row_exp = rel_exp.iloc[30]
        for k in EXPERT_KEYS_ORDER:
            eid = k.upper().replace("_", "-")
            self.assertAlmostEqual(trails[eid], float(row_exp[f"causal_trail_ret_20_{k}"]), places=5)


if __name__ == "__main__":
    unittest.main()

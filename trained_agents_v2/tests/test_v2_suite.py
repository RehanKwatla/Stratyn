"""Comprehensive V2 Automated Test Suite (Stages 1-6).

Uses Python stdlib unittest so it runs with zero external test-runner dependency,
and exports structured verification results to automated_test_results.json.
"""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from trained_agents_v2.common.features import (
    ALL_FEATURE_COLUMNS,
    SPECIALIST_FEATURES,
    build_all_v2_features,
    build_benchmark_context_features,
)
from trained_agents_v2.common.specialist_model import SpecialistV2Model, sha256_bytes_file
from trained_agents_v2.common.specs import SPECIALIST_DIRS, SPECIALIST_SPECS
from trained_agents_v2.common.splits import V2_SPLIT_SPEC, apply_preprocessor, compute_symbol_split_labels, fit_train_preprocessor
from trained_agents_v2.common.targets import compute_common_economic_outcomes

ROOT = Path(__file__).resolve().parents[2]
ART_V2 = ROOT / "artifacts" / "ml" / "v2"
MODELS_V2 = ROOT / "trained_agents_v2"


class TestPhase51DataIntegrity(unittest.TestCase):
    def test_adjusted_validation_passed(self):
        val = json.loads((ART_V2 / "data_audit" / "adjusted_ohlcv_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(val["gate_5_1_status"], "PASS")
        self.assertEqual(val["cleaned_adjusted_panel"]["post_clean_high_lt_low"], 0)
        self.assertEqual(val["cleaned_adjusted_panel"]["post_clean_nonpositive_adj_prices"], 0)
        self.assertEqual(val["corporate_action_validation"]["unadjusted_split_suspects_count"], 6)

    def test_v1_preservation_unchanged(self):
        prev = json.loads((ROOT / "artifacts" / "hybrid_remediation" / "_hashes_before.json").read_text(encoding="utf-8"))
        for rel, info in prev["trained_agents"].items():
            p = ROOT / rel.replace("\\", "/")
            self.assertTrue(p.exists(), f"Missing preserved V1 file: {rel}")
            self.assertEqual(sha256_bytes_file(p), info["sha256"], f"Modified V1 file: {rel}")


class TestPhase52SplitsAndLeakage(unittest.TestCase):
    def test_leakage_audit_passed(self):
        leak = json.loads((ART_V2 / "data_audit" / "leakage_validation.json").read_text(encoding="utf-8"))
        self.assertTrue(leak["all_passed"])
        self.assertEqual(leak["gate_5_2_status"], "PASS")

    def test_sequence_and_outcome_isolation(self):
        dates = pd.bdate_range("2020-01-01", "2026-10-23")
        sp = compute_symbol_split_labels(dates, seq_len=30, horizon_bars=20, entry_lag=1)
        b = V2_SPLIT_SPEC["boundaries"]
        tr = sp[sp["split"] == "train"]
        va = sp[sp["split"] == "val"]
        te = sp[sp["split"] == "test"]
        ho = sp[sp["split"] == "final_holdout"]
        self.assertLessEqual(pd.Timestamp(tr["outcome_end_date"].max()), pd.Timestamp(b["train_end"]))
        self.assertGreaterEqual(pd.Timestamp(va["seq_start_date"].min()), pd.Timestamp(b["val_raw_start"]))
        self.assertLessEqual(pd.Timestamp(va["outcome_end_date"].max()), pd.Timestamp(b["val_end"]))
        self.assertGreaterEqual(pd.Timestamp(te["seq_start_date"].min()), pd.Timestamp(b["test_raw_start"]))
        self.assertGreaterEqual(pd.Timestamp(ho["seq_start_date"].min()), pd.Timestamp(b["holdout_raw_start"]))

    def test_scaler_isolation(self):
        x_tr = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
        pre = fit_train_preprocessor(x_tr, ["a", "b"], clip=5.0)
        self.assertAlmostEqual(pre["mean"][0], 2.0, places=5)
        x_te = np.array([[1000.0, np.nan]], dtype=np.float32)
        out = apply_preprocessor(x_te, pre)
        self.assertEqual(out[0, 0], 5.0)
        self.assertAlmostEqual(out[0, 1], 0.0, places=5)


class TestPhase53And54Causality(unittest.TestCase):
    def test_feature_and_target_causality(self):
        rng = np.random.default_rng(7)
        dates = pd.bdate_range("2018-01-01", periods=500)
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=len(dates))))
        df = pd.DataFrame({
            "date": dates,
            "adj_open": px * 0.998,
            "adj_high": px * 1.01,
            "adj_low": px * 0.99,
            "adj_close": px,
            "close": px,
            "adj_volume": rng.integers(10000, 100000, size=len(dates)).astype(float),
            "volume": rng.integers(10000, 100000, size=len(dates)).astype(float),
        })
        bench = pd.DataFrame({"adj_open": px * 0.999, "adj_close": px}, index=dates)
        bf = build_benchmark_context_features(bench)
        f1 = build_all_v2_features(df, bf)
        t1 = compute_common_economic_outcomes(df, bench)

        df2 = df.copy()
        df2.loc[350:, ["adj_open", "adj_high", "adj_low", "adj_close", "close"]] *= 2.0
        bench2 = bench.copy()
        bench2.iloc[350:] *= 1.5
        bf2 = build_benchmark_context_features(bench2)
        f2 = build_all_v2_features(df2, bf2)
        t2 = compute_common_economic_outcomes(df2, bench2)

        diff_feat = (f1.loc[:349, ALL_FEATURE_COLUMNS] - f2.loc[:349, ALL_FEATURE_COLUMNS]).abs().max().max()
        self.assertEqual(float(diff_feat), 0.0)
        tcols = [c for c in t1.columns if c.startswith("sp0")]
        diff_tgt = (t1.loc[:320, tcols] - t2.loc[:320, tcols]).abs().max().max()
        self.assertAlmostEqual(float(diff_tgt), 0.0, places=10)


class TestPhase55And56Models(unittest.TestCase):
    def test_checkpoints_determinism_and_sp05_role_separation(self):
        rng = np.random.default_rng(123)
        dates = pd.bdate_range("2020-01-01", periods=360)
        px = 500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, size=len(dates))))
        df = pd.DataFrame({
            "date": dates, "open": px, "high": px * 1.01, "low": px * 0.99,
            "close": px, "adj_close": px, "volume": np.full(len(dates), 50000.0),
        })
        bench = pd.DataFrame({"open": px, "close": px, "adj_close": px}, index=dates)

        for spec_id, sub_dir in SPECIALIST_DIRS.items():
            mdir = MODELS_V2 / sub_dir
            manifest = json.loads((mdir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("model", manifest["sha256"])

            m = SpecialistV2Model.load(mdir)
            o1 = m.predict_from_ohlcv("TESTSYM", df, bench)
            o2 = m.predict_from_ohlcv("TESTSYM", df, bench)
            self.assertEqual(o1.data_quality_status, "OK")
            self.assertEqual(o1.directional_score, o2.directional_score)
            self.assertEqual(o1.risk_estimate, o2.risk_estimate)
            self.assertTrue(0.0 <= o1.confidence <= 1.0)
            self.assertTrue(0.0 <= o1.trade_suitability <= 1.0)

            # SP-05 strict role separation: never emits directional score or expected return
            if spec_id == "SP-05":
                self.assertEqual(o1.role, "RISK_ONLY")
                self.assertEqual(o1.directional_score, 0.0)
                self.assertIsNone(o1.expected_return)

            # Failure handling: insufficient history returns INSUFFICIENT_HISTORY gracefully
            o_short = m.predict_from_ohlcv("TESTSYM", df.iloc[-10:], bench)
            self.assertEqual(o_short.data_quality_status, "INSUFFICIENT_HISTORY")

    def test_calibration_regime_walkforward_and_cross_symbol_reports(self):
        cal = json.loads((ART_V2 / "calibration" / "probability_calibration_report.json").read_text(encoding="utf-8"))
        wf = json.loads((ART_V2 / "evaluation" / "walk_forward_validation.json").read_text(encoding="utf-8"))
        reg = json.loads((ART_V2 / "regime_analysis" / "regime_conditional_performance.json").read_text(encoding="utf-8"))
        cs = json.loads((ART_V2 / "evaluation" / "cross_symbol_validation.json").read_text(encoding="utf-8"))
        for sid in SPECIALIST_SPECS:
            self.assertIn(sid, cal)
            self.assertEqual(len(wf[sid]), 5)
            self.assertIn("regime_mkt_dir:Bullish", reg[sid]["test"])
            self.assertIn("unseen_100_test", cs[sid])


def run_suite_and_save():
    rep_dir = ART_V2 / "final_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(__import__(__name__, fromlist=["*"]))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "all_passed": result.wasSuccessful(),
    }
    (rep_dir / "automated_test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_suite_and_save()
    if not res["all_passed"]:
        raise SystemExit(1)

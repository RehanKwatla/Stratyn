"""Re-calibrate (Temperature Scaling on Val) and re-evaluate saved V2 specialists with cash-preserving SP-05 gate."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from trained_agents_v2.common.data_loader import extract_specialist_sequences, load_v2_panel
from trained_agents_v2.common.evaluation import (
    apply_calibrators,
    compute_portfolio_stats,
    compute_predictive_metrics,
    fit_val_calibrators,
    run_specialist_daily_backtest,
)
from trained_agents_v2.common.specialist_model import SpecialistV2Model, sha256_bytes_file
from trained_agents_v2.common.specs import SPECIALIST_DIRS, SPECIALIST_SPECS
from trained_agents_v2.common.train_and_validate_v2 import (
    _evaluate_sp05_risk_gate,
    _generate_phase55_56_charts,
    _tune_threshold_on_val,
    classify_specialist_evidence,
)

ROOT = Path(__file__).resolve().parents[2]
V2_MODELS_DIR = ROOT / "trained_agents_v2"
V2_ART_DIR = ROOT / "artifacts" / "ml" / "v2"


def main():
    panel = load_v2_panel()
    bench_df = pd.read_parquet(V2_ART_DIR / "datasets" / "benchmark_nifty50.parquet")
    wf_report = json.loads((V2_ART_DIR / "evaluation" / "walk_forward_validation.json").read_text(encoding="utf-8"))
    train_history = json.loads((V2_ART_DIR / "training" / "training_history.json").read_text(encoding="utf-8"))
    train_configs = json.loads((V2_ART_DIR / "training" / "training_configurations.json").read_text(encoding="utf-8"))
    model_hashes = json.loads((V2_ART_DIR / "training" / "model_hashes.json").read_text(encoding="utf-8"))

    indiv_perf, cal_report, econ_backtest, regime_perf, stat_sig_report, cross_sym_report = {}, {}, {}, {}, {}, {}
    test_daily_returns_lo, test_scores_for_corr = {}, {}

    for spec_id, spec in SPECIALIST_SPECS.items():
        sp_dir = V2_MODELS_DIR / SPECIALIST_DIRS[spec_id]
        model = SpecialistV2Model.load(sp_dir)
        pre = model.preprocessor

        # Fit 1-parameter logit TemperatureCalibrator on Validation ONLY
        sx_va, yr_va, yc_va, meta_va, _ = extract_specialist_sequences(
            panel, spec_id, "val", cohort_filter="in_train_pool", seq_len=30, stride=1, preprocessor=pre
        )
        rp_va, cp_raw_va, _ = model.predict_batch(sx_va)
        new_cals = fit_val_calibrators(yc_va, cp_raw_va, spec.clf_targets)
        model.calibrators = new_cals

        # Update entry threshold on Val if directional
        cp_cal_va = apply_calibrators(cp_raw_va, spec.clf_targets, new_cals)
        sig_va = model.compute_directional_and_risk_signals(rp_va, cp_cal_va)
        if spec.role == "DIRECTIONAL":
            th_info = _tune_threshold_on_val(meta_va, sig_va["directional_score"])
            model.config["entry_threshold"] = th_info["selected_entry_threshold"]
            train_configs[spec_id]["entry_threshold"] = th_info["selected_entry_threshold"]

        # Persist updated calibrators & hashes
        hashes = model.save(sp_dir)
        model_hashes[spec_id] = hashes

        splits_to_eval = {
            "val": ("val", "in_train_pool"),
            "test": ("test", "in_train_pool"),
            "test_eval30": ("test", "in_eval_30"),
            "test_unseen100": ("test", "in_unseen_100"),
            "final_holdout_exposed_quant": ("final_holdout", "in_train_pool"),
            "final_holdout_eval30": ("final_holdout", "in_eval_30"),
        }
        eval_preds, eval_cal_metrics, eval_bt, eval_reg, eval_sig = {}, {}, {}, {}, {}

        for tag, (sp_name, coh) in splits_to_eval.items():
            sx, yr, yc, mdf, _ = extract_specialist_sequences(
                panel, spec_id, sp_name, cohort_filter=coh, seq_len=30, stride=1, preprocessor=pre
            )
            rp_s, cp_raw_s, cp_cal_s = model.predict_batch(sx)
            sig_s = model.compute_directional_and_risk_signals(rp_s, cp_cal_s)

            pm_raw = compute_predictive_metrics(yr, rp_s, spec.reg_targets, yc, cp_raw_s, spec.clf_targets)
            pm_cal = compute_predictive_metrics(yr, rp_s, spec.reg_targets, yc, cp_cal_s, spec.clf_targets)
            eval_preds[tag] = pm_cal
            eval_cal_metrics[tag] = {
                "temperatures": {k: round(float(v.temperature), 4) for k, v in new_cals.items()},
                "raw_brier": {k: v["brier_score"] for k, v in pm_raw["classification"].items()},
                "cal_brier": {k: v["brier_score"] for k, v in pm_cal["classification"].items()},
                "raw_ece": {k: v["ece"] for k, v in pm_raw["classification"].items()},
                "cal_ece": {k: v["ece"] for k, v in pm_cal["classification"].items()},
                "cal_reliability_bins": {k: v["reliability_bins"] for k, v in pm_cal["classification"].items()},
            }

            if spec.role == "DIRECTIONAL":
                th = float(model.config["entry_threshold"])
                r_lo, _, _, st_lo = run_specialist_daily_backtest(mdf, sig_s["directional_score"], mode="long_only", entry_threshold=th, oneway_cost_bps=15.0)
                r_ls, _, _, st_ls = run_specialist_daily_backtest(mdf, sig_s["directional_score"], mode="long_short", entry_threshold=th, oneway_cost_bps=15.0)
                eval_bt[tag] = {"long_only": st_lo, "long_short": st_ls}
                eval_reg[tag] = st_lo.get("by_regime", {})
                eval_sig[tag] = st_lo.get("bootstrap", {})
                if tag == "test":
                    test_daily_returns_lo[spec_id] = r_lo
                    test_scores_for_corr[spec_id] = pd.Series(sig_s["directional_score"], index=pd.MultiIndex.from_frame(mdf[["symbol", "date"]]))
            else:
                gate_res = _evaluate_sp05_risk_gate(mdf, sig_s)
                eval_bt[tag] = gate_res
                eval_reg[tag] = gate_res["sp05_soft_exposure_scaled"].get("by_regime", {})
                eval_sig[tag] = gate_res["sp05_soft_exposure_scaled"].get("bootstrap", {})
                if tag == "test":
                    test_scores_for_corr[spec_id] = pd.Series(sig_s["risk_estimate"], index=pd.MultiIndex.from_frame(mdf[["symbol", "date"]]))

        cls_info = classify_specialist_evidence(
            spec_id,
            eval_preds["test"],
            eval_preds["test_unseen100"],
            eval_bt["test"].get("long_only") if spec.role == "DIRECTIONAL" else None,
            eval_bt["test"].get("long_short") if spec.role == "DIRECTIONAL" else None,
            wf_report[spec_id],
            eval_bt["test"] if spec.role == "RISK_ONLY" else None,
        )
        print(f"{spec_id} -> {cls_info['classification']} ({cls_info['readiness']}) | cal_ece_test={eval_cal_metrics['test']['cal_ece'][spec.primary_clf_pos]:.4f}")
        indiv_perf[spec_id] = {"classification": cls_info, "predictive_by_split": eval_preds}
        cal_report[spec_id] = eval_cal_metrics
        econ_backtest[spec_id] = eval_bt
        regime_perf[spec_id] = eval_reg
        stat_sig_report[spec_id] = eval_sig
        cross_sym_report[spec_id] = {
            "train_pool_test": eval_preds["test"]["regression"][spec.primary_reg_target],
            "unseen_100_test": eval_preds["test_unseen100"]["regression"][spec.primary_reg_target],
            "eval_30_test": eval_preds["test_eval30"]["regression"][spec.primary_reg_target],
            "unseen_100_clf": eval_preds["test_unseen100"]["classification"][spec.primary_clf_pos],
        }

    benchmarks_bt = {}
    for btag, sp_name in [("val", "val"), ("test", "test"), ("final_holdout_exposed_quant", "final_holdout")]:
        sub_m = panel[(panel["in_train_pool"] == True) & (panel["split"] == sp_name)].copy()  # noqa: E712
        _, _, _, ew_st = run_specialist_daily_backtest(sub_m, np.ones(len(sub_m)), mode="long_only_fixed_scale", entry_threshold=0.0, oneway_cost_bps=15.0)
        b_sub = bench_df.loc[sub_m["date"].min():sub_m["date"].max()].copy()
        b_ret = (b_sub["adj_open"].shift(-2) / b_sub["adj_open"].shift(-1) - 1.0).dropna()
        benchmarks_bt[btag] = {"equal_weight_universe_lo": ew_st, "nifty50_buy_hold": compute_portfolio_stats(b_ret)}

    corr_df = pd.DataFrame(test_scores_for_corr).dropna()
    corr_mat = corr_df.corr().round(4).to_dict()

    (V2_ART_DIR / "training" / "training_configurations.json").write_text(json.dumps(train_configs, indent=2), encoding="utf-8")
    (V2_ART_DIR / "training" / "model_hashes.json").write_text(json.dumps(model_hashes, indent=2), encoding="utf-8")
    (V2_ART_DIR / "calibration" / "probability_calibration_report.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    (V2_ART_DIR / "evaluation" / "individual_model_performance.json").write_text(json.dumps(indiv_perf, indent=2), encoding="utf-8")
    (V2_ART_DIR / "evaluation" / "economic_backtest_report.json").write_text(json.dumps({"specialists": econ_backtest, "benchmarks": benchmarks_bt}, indent=2), encoding="utf-8")
    (V2_ART_DIR / "evaluation" / "cross_symbol_validation.json").write_text(json.dumps(cross_sym_report, indent=2), encoding="utf-8")
    (V2_ART_DIR / "evaluation" / "statistical_significance_report.json").write_text(json.dumps(stat_sig_report, indent=2), encoding="utf-8")
    (V2_ART_DIR / "regime_analysis" / "regime_conditional_performance.json").write_text(json.dumps(regime_perf, indent=2), encoding="utf-8")
    (V2_ART_DIR / "evaluation" / "cross_model_correlation.json").write_text(json.dumps(corr_mat, indent=2), encoding="utf-8")

    _generate_phase55_56_charts(train_history, cal_report, econ_backtest, wf_report, corr_df, test_daily_returns_lo, benchmarks_bt)
    print("Re-calibration and re-evaluation complete!")


if __name__ == "__main__":
    main()

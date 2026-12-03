"""Phase 5.4C: Architecture Selection & Feature Importance Research (Train -> Validation ONLY).

Compares 5 candidate architectures across all 5 specialists on identical chronological Train/Val splits:
  1. linear_baseline (Ridge + LogisticRegression)
  2. hist_gbm_multilag (HistGradientBoosting over causal multi-lag summary)
  3. causal_tcn_multitask (1D Dilated Causal TCN)
  4. gru_multitask (2-layer GRU Multi-Task)
  5. causal_transformer_multitask (Causal Self-Attention Transformer)

Test and Final Holdout are NEVER touched during architecture selection.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from trained_agents_v2.common.architectures import (
    CausalTCNMultiTaskNet,
    CausalTransformerMultiTaskNet,
    GRUMultiTaskNet,
    HGBMultiTaskModel,
    LinearMultiTaskModel,
    build_causal_tabular_summary,
    predict_pytorch_multitask,
    train_pytorch_multitask,
)
from trained_agents_v2.common.data_loader import extract_specialist_sequences, load_v2_panel
from trained_agents_v2.common.evaluation import compute_predictive_metrics, run_specialist_daily_backtest
from trained_agents_v2.common.specs import SPECIALIST_SPECS

ROOT = Path(__file__).resolve().parents[2]
FEAT_DIR = ROOT / "artifacts" / "ml" / "v2" / "feature_engineering"
TRAIN_DIR = ROOT / "artifacts" / "ml" / "v2" / "training"


def score_candidate_on_val(
    spec_id: str,
    reg_pred: np.ndarray,
    clf_prob: np.ndarray,
    y_reg_val: np.ndarray,
    y_clf_val: np.ndarray,
    meta_val: pd.DataFrame,
) -> dict[str, Any]:
    spec = SPECIALIST_SPECS[spec_id]
    pm = compute_predictive_metrics(
        y_reg_val, reg_pred, spec.reg_targets,
        y_clf_val, clf_prob, spec.clf_targets,
    )
    prim_reg_ic = pm["regression"][spec.primary_reg_target]["spearman_ic"]
    prim_clf_auc = pm["classification"][spec.primary_clf_pos]["roc_auc"]
    prim_clf_brier = pm["classification"][spec.primary_clf_pos]["brier_score"]

    if spec.role == "DIRECTIONAL":
        # Score = primary reg prediction + probability edge
        p_pos = clf_prob[:, 0]
        p_neg = clf_prob[:, 1] if clf_prob.shape[1] > 1 else (1.0 - p_pos)
        dir_signal = 0.5 * np.tanh(reg_pred[:, 0]) + 0.5 * (p_pos - p_neg)
        _, _, _, bt_lo = run_specialist_daily_backtest(
            meta_val, dir_signal, mode="long_only", entry_threshold=0.05, oneway_cost_bps=15.0
        )
        val_sharpe_lo = bt_lo["sharpe"]
        sel_score = prim_reg_ic + 0.5 * (prim_clf_auc - 0.5) + 0.15 * max(min(val_sharpe_lo, 2.0), -2.0)
        extra = {"val_long_only_sharpe": val_sharpe_lo, "val_long_only_ret": bt_lo["net_return"]}
    else:
        rv_ic = pm["regression"]["sp05_target_fwd_rv_10"]["spearman_ic"]
        suit_ic = pm["regression"]["sp05_target_suitability"]["spearman_ic"]
        sel_score = prim_reg_ic + rv_ic + (prim_clf_auc - 0.5)
        extra = {"rv_spearman_ic": rv_ic, "suitability_spearman_ic": suit_ic}

    return {
        "primary_reg_spearman_ic": prim_reg_ic,
        "primary_clf_roc_auc": prim_clf_auc,
        "primary_clf_brier": prim_clf_brier,
        "selection_score": round(float(sel_score), 4),
        **extra,
        "full_metrics": pm,
    }


def run_architecture_benchmark(seed: int = 42) -> dict[str, Any]:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cached V2 master panel...", flush=True)
    panel = load_v2_panel()

    benchmark_results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Train (stride=5, 2008-2022) -> Validation (stride=1, 2023-2024). Test & Final Holdout untouched.",
        "specialists": {},
    }
    feat_sel_report: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "specialists": {}}

    for spec_id, spec in SPECIALIST_SPECS.items():
        print(f"\n=== Benchmarking Architectures for {spec_id} ({spec.name}) ===", flush=True)
        t_sp = time.time()
        seq_tr, yreg_tr, yclf_tr, meta_tr, pre = extract_specialist_sequences(
            panel, spec_id, "train", cohort_filter="in_train_pool", seq_len=30, stride=10, max_samples=40000, seed=seed
        )
        seq_va, yreg_va, yclf_va, meta_va, _ = extract_specialist_sequences(
            panel, spec_id, "val", cohort_filter="in_train_pool", seq_len=30, stride=1, preprocessor=pre, seed=seed
        )
        n_feat = seq_tr.shape[2]
        n_reg = yreg_tr.shape[1]
        n_clf = yclf_tr.shape[1]
        print(f"  Samples: train={len(seq_tr):,}, val={len(seq_va):,}, features={n_feat}", flush=True)

        candidates = {}

        # 1. Linear Baseline
        m_lin = LinearMultiTaskModel(spec.reg_targets, spec.clf_targets)
        info_lin = m_lin.fit(seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va)
        rp, cp = m_lin.predict(seq_va)
        res_lin = score_candidate_on_val(spec_id, rp, cp, yreg_va, yclf_va, meta_va)
        res_lin["train_info"] = info_lin
        candidates["linear_baseline"] = res_lin
        print(f"  [linear_baseline] IC={res_lin['primary_reg_spearman_ic']:.4f} AUC={res_lin['primary_clf_roc_auc']:.4f} Score={res_lin['selection_score']:.4f}", flush=True)

        # 2. HistGradientBoosting Multi-Lag
        m_hgb = HGBMultiTaskModel(spec.reg_targets, spec.clf_targets, max_iter=120, seed=seed)
        info_hgb = m_hgb.fit(seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va)
        rp, cp = m_hgb.predict(seq_va)
        res_hgb = score_candidate_on_val(spec_id, rp, cp, yreg_va, yclf_va, meta_va)
        res_hgb["train_info"] = info_hgb
        candidates["hist_gbm_multilag"] = res_hgb
        print(f"  [hist_gbm_multilag] IC={res_hgb['primary_reg_spearman_ic']:.4f} AUC={res_hgb['primary_clf_roc_auc']:.4f} Score={res_hgb['selection_score']:.4f}", flush=True)

        # Fast Causal Feature Ranking on Validation (Spearman IC of each feature vs primary target)
        x_va_last = seq_va[:, -1, :]
        y_prim_va = yreg_va[:, 0]
        feat_ics = []
        for j, fname in enumerate(spec.feature_columns):
            ic_j = float(spearmanr(x_va_last[:, j], y_prim_va).statistic)
            feat_ics.append({"feature": fname, "val_spearman_ic": round(ic_j if np.isfinite(ic_j) else 0.0, 5)})
        feat_ics.sort(key=lambda d: abs(d["val_spearman_ic"]), reverse=True)
        feat_sel_report["specialists"][spec_id] = {
            "total_base_features": len(spec.feature_columns),
            "top_15_val_features_by_abs_ic": feat_ics[:15],
        }

        # 3. Causal TCN Multi-Task
        net_tcn = CausalTCNMultiTaskNet(n_feat, n_reg, n_clf, channels=48, dropout=0.25)
        net_tcn, info_tcn = train_pytorch_multitask(
            net_tcn, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=6, batch_size=1024, lr=1e-3, patience=2, seed=seed,
        )
        rp, cp = predict_pytorch_multitask(net_tcn, seq_va, np.array(info_tcn["reg_mean"], np.float32), np.array(info_tcn["reg_std"], np.float32))
        res_tcn = score_candidate_on_val(spec_id, rp, cp, yreg_va, yclf_va, meta_va)
        res_tcn["train_info"] = {k: v for k, v in info_tcn.items() if k != "history"}
        candidates["causal_tcn_multitask"] = res_tcn
        print(f"  [causal_tcn_multitask] IC={res_tcn['primary_reg_spearman_ic']:.4f} AUC={res_tcn['primary_clf_roc_auc']:.4f} Score={res_tcn['selection_score']:.4f}", flush=True)

        # 4. GRU Multi-Task
        net_gru = GRUMultiTaskNet(n_feat, n_reg, n_clf, hidden=64, num_layers=2, dropout=0.25)
        net_gru, info_gru = train_pytorch_multitask(
            net_gru, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=6, batch_size=1024, lr=1e-3, patience=2, seed=seed,
        )
        rp, cp = predict_pytorch_multitask(net_gru, seq_va, np.array(info_gru["reg_mean"], np.float32), np.array(info_gru["reg_std"], np.float32))
        res_gru = score_candidate_on_val(spec_id, rp, cp, yreg_va, yclf_va, meta_va)
        res_gru["train_info"] = {k: v for k, v in info_gru.items() if k != "history"}
        candidates["gru_multitask"] = res_gru
        print(f"  [gru_multitask] IC={res_gru['primary_reg_spearman_ic']:.4f} AUC={res_gru['primary_clf_roc_auc']:.4f} Score={res_gru['selection_score']:.4f}", flush=True)

        # 5. Causal Transformer Multi-Task
        net_xf = CausalTransformerMultiTaskNet(n_feat, n_reg, n_clf, d_model=48, nhead=4, num_layers=2, dropout=0.25, seq_len=30)
        net_xf, info_xf = train_pytorch_multitask(
            net_xf, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=6, batch_size=1024, lr=8e-4, patience=2, seed=seed,
        )
        rp, cp = predict_pytorch_multitask(net_xf, seq_va, np.array(info_xf["reg_mean"], np.float32), np.array(info_xf["reg_std"], np.float32))
        res_xf = score_candidate_on_val(spec_id, rp, cp, yreg_va, yclf_va, meta_va)
        res_xf["train_info"] = {k: v for k, v in info_xf.items() if k != "history"}
        candidates["causal_transformer_multitask"] = res_xf
        print(f"  [causal_transformer_multitask] IC={res_xf['primary_reg_spearman_ic']:.4f} AUC={res_xf['primary_clf_roc_auc']:.4f} Score={res_xf['selection_score']:.4f}", flush=True)

        # Select best architecture (parsimony preference if simpler model is within 0.005 of top complex score)
        order = ["linear_baseline", "hist_gbm_multilag", "causal_tcn_multitask", "gru_multitask", "causal_transformer_multitask"]
        best_arch = max(order, key=lambda a: candidates[a]["selection_score"])
        best_score = candidates[best_arch]["selection_score"]
        for simpler in order:
            if candidates[simpler]["selection_score"] >= best_score - 0.005:
                selected_arch = simpler
                break
        else:
            selected_arch = best_arch

        benchmark_results["specialists"][spec_id] = {
            "selected_architecture": selected_arch,
            "best_raw_architecture": best_arch,
            "parsimony_applied": selected_arch != best_arch,
            "elapsed_sec": round(time.time() - t_sp, 2),
            "candidates": candidates,
        }
        print(f"  => SELECTED for {spec_id}: {selected_arch} (raw best: {best_arch})", flush=True)

    (TRAIN_DIR / "architecture_benchmark.json").write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")
    (FEAT_DIR / "feature_selection_report.json").write_text(json.dumps(feat_sel_report, indent=2), encoding="utf-8")

    # Write model_architecture_report.md
    md = f"""# STRATYN ML V2 — Phase 5.4 Model Architecture Research & Selection Report

**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Selection Protocol:** Strictly Train (`2008-01-01`–`2022-12-30`) -> Validation (`2023-01-16`–`2024-09-30`). Test & Final Holdout untouched.  
**Parsimony Rule:** Simpler architectures are retained if within `0.005` composite validation score of more complex neural networks.

---

## 1. Architecture Benchmark Summary (Validation Split)

| Specialist | Linear | HistGBM MultiLag | Causal TCN | GRU MultiTask | Causal Transformer | **Selected V2 Architecture** |
|---|---:|---:|---:|---:|---:|---|
"""
    for spec_id, info in benchmark_results["specialists"].items():
        c = info["candidates"]
        md += (
            f"| **{spec_id}** | {c['linear_baseline']['selection_score']:.4f} | "
            f"{c['hist_gbm_multilag']['selection_score']:.4f} | "
            f"{c['causal_tcn_multitask']['selection_score']:.4f} | "
            f"{c['gru_multitask']['selection_score']:.4f} | "
            f"{c['causal_transformer_multitask']['selection_score']:.4f} | "
            f"**`{info['selected_architecture']}`** |\n"
        )
    (TRAIN_DIR / "model_architecture_report.md").write_text(md, encoding="utf-8")
    print("\nArchitecture benchmark complete! Saved model_architecture_report.md", flush=True)
    return benchmark_results


if __name__ == "__main__":
    run_architecture_benchmark()

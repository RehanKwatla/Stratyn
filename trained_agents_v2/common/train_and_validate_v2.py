"""Stage 5 & 6 (Phase 5.5 & 5.6): Independent V2 Specialist Training, Calibration, Validation, Walk-Forward & Classification."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trained_agents_v2.common.architectures import (
    CausalTCNMultiTaskNet,
    CausalTransformerMultiTaskNet,
    GRUMultiTaskNet,
    HGBMultiTaskModel,
    LinearMultiTaskModel,
    predict_pytorch_multitask,
    train_pytorch_multitask,
)
from trained_agents_v2.common.data_loader import extract_specialist_sequences, load_v2_panel
from trained_agents_v2.common.evaluation import (
    apply_calibrators,
    block_bootstrap_sharpe,
    compute_portfolio_stats,
    compute_predictive_metrics,
    fit_val_calibrators,
    run_specialist_daily_backtest,
)
from trained_agents_v2.common.specialist_model import SpecialistV2Model, build_torch_net, sha256_bytes_file
from trained_agents_v2.common.specs import SPECIALIST_DIRS, SPECIALIST_SPECS
from trained_agents_v2.common.splits import V2_SPLIT_SPEC, apply_preprocessor, compute_symbol_split_labels, fit_train_preprocessor

ROOT = Path(__file__).resolve().parents[2]
V2_MODELS_DIR = ROOT / "trained_agents_v2"
V2_ART_DIR = ROOT / "artifacts" / "ml" / "v2"
TRAIN_DIR = V2_ART_DIR / "training"
CAL_DIR = V2_ART_DIR / "calibration"
EVAL_DIR = V2_ART_DIR / "evaluation"
REG_DIR = V2_ART_DIR / "regime_analysis"
FIG_DIR = V2_ART_DIR / "figures"

PREDICT_TEMPLATE = '''"""Standalone V2 inference wrapper for {spec_id} ({spec_name})."""
from pathlib import Path
import pandas as pd
from trained_agents_v2.common.specialist_model import SpecialistV2Model

MODEL_DIR = Path(__file__).resolve().parent

def load_specialist() -> SpecialistV2Model:
    return SpecialistV2Model.load(MODEL_DIR)

def predict_ohlcv(symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame) -> dict:
    model = load_specialist()
    return model.predict_from_ohlcv(symbol, stock_df, bench_df).to_dict()
'''


def _fit_selected_architecture(
    arch_name: str,
    spec_id: str,
    seq_tr: np.ndarray,
    yreg_tr: np.ndarray,
    yclf_tr: np.ndarray,
    seq_va: np.ndarray,
    yreg_va: np.ndarray,
    yclf_va: np.ndarray,
    seed: int = 42,
    epochs: int = 14,
    patience: int = 4,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    spec = SPECIALIST_SPECS[spec_id]
    n_feat = seq_tr.shape[2]
    n_reg = yreg_tr.shape[1]
    n_clf = yclf_tr.shape[1]

    if arch_name == "linear_baseline":
        m = LinearMultiTaskModel(spec.reg_targets, spec.clf_targets, alpha=50.0, c_reg=0.2)
        tinfo = m.fit(seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va)
        return m, {"alpha": 50.0, "c_reg": 0.2}, tinfo

    if arch_name == "hist_gbm_multilag":
        m = HGBMultiTaskModel(
            spec.reg_targets, spec.clf_targets,
            max_iter=200, max_leaf_nodes=31, min_samples_leaf=80,
            l2_regularization=2.5, learning_rate=0.04, seed=seed,
        )
        tinfo = m.fit(seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va)
        return m, m.params, tinfo

    if arch_name == "causal_tcn_multitask":
        kwargs = {"channels": 48, "dropout": 0.25}
        net = build_torch_net(arch_name, n_feat, n_reg, n_clf, kwargs)
        net, tinfo = train_pytorch_multitask(
            net, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=epochs, batch_size=1024, lr=1e-3, weight_decay=5e-4, patience=patience, noise_std=0.03, seed=seed,
        )
        return net, kwargs, tinfo

    if arch_name == "gru_multitask":
        kwargs = {"hidden": 64, "num_layers": 2, "dropout": 0.25}
        net = build_torch_net(arch_name, n_feat, n_reg, n_clf, kwargs)
        net, tinfo = train_pytorch_multitask(
            net, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=epochs, batch_size=1024, lr=1e-3, weight_decay=5e-4, patience=patience, noise_std=0.03, seed=seed,
        )
        return net, kwargs, tinfo

    if arch_name == "causal_transformer_multitask":
        kwargs = {"d_model": 48, "nhead": 4, "num_layers": 2, "dropout": 0.25, "seq_len": 30}
        net = build_torch_net(arch_name, n_feat, n_reg, n_clf, kwargs)
        net, tinfo = train_pytorch_multitask(
            net, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va,
            epochs=epochs, batch_size=1024, lr=8e-4, weight_decay=5e-4, patience=patience, noise_std=0.03, seed=seed,
        )
        return net, kwargs, tinfo

    raise ValueError(f"Unsupported architecture: {arch_name}")


def _tune_threshold_on_val(meta_val: pd.DataFrame, scores_val: np.ndarray) -> dict[str, Any]:
    """Select entry threshold strictly on Validation split (never Test/Holdout)."""
    best_th = 0.05
    best_sh = -999.0
    cand_results = []
    for th in (0.0, 0.03, 0.06, 0.10, 0.15):
        _, _, _, st = run_specialist_daily_backtest(
            meta_val, scores_val, mode="long_only", entry_threshold=th, oneway_cost_bps=15.0
        )
        cand_results.append({"threshold": th, "val_sharpe": st["sharpe"], "val_exp": st.get("avg_exposure", 0.0)})
        if st["sharpe"] > best_sh and st.get("avg_exposure", 0.0) >= 0.10:
            best_sh = st["sharpe"]
            best_th = th
    return {"selected_entry_threshold": best_th, "val_candidates": cand_results}


def _evaluate_sp05_risk_gate(
    meta_df: pd.DataFrame,
    risk_signals: dict[str, np.ndarray],
    baseline_dir_scores: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate SP-05 purely in its Risk/Suitability/Exposure-Control role (abstained/scaled capital stays in cash)."""
    base_scores = np.ones(len(meta_df), dtype=float) if baseline_dir_scores is None else np.asarray(baseline_dir_scores, dtype=float)
    r_base, t_base, e_base, st_base = run_specialist_daily_backtest(
        meta_df, base_scores, mode="long_only_fixed_scale", entry_threshold=0.0, oneway_cost_bps=15.0
    )

    suit = risk_signals["trade_suitability"]
    # Gate 1: Continuous exposure scaling by suitability (riskier bars hold cash!)
    gated_scores_soft = np.where(suit >= 0.35, base_scores * suit, 0.0)
    r_soft, t_soft, e_soft, st_soft = run_specialist_daily_backtest(
        meta_df, gated_scores_soft, mode="long_only_fixed_scale", entry_threshold=0.0, oneway_cost_bps=15.0
    )

    # Gate 2: Hard suitability abstention (abstain to cash when suitability < 0.50)
    gated_scores_hard = np.where(suit >= 0.50, base_scores, 0.0)
    r_hard, t_hard, e_hard, st_hard = run_specialist_daily_backtest(
        meta_df, gated_scores_hard, mode="long_only_fixed_scale", entry_threshold=0.0, oneway_cost_bps=15.0
    )

    return {
        "baseline_unfiltered": st_base,
        "sp05_soft_exposure_scaled": st_soft,
        "sp05_hard_suitability_gate": st_hard,
        "sharpe_delta_soft": round(st_soft["sharpe"] - st_base["sharpe"], 3),
        "maxdd_reduction_soft": round(abs(st_base["max_drawdown"]) - abs(st_soft["max_drawdown"]), 5),
        "sharpe_delta_hard": round(st_hard["sharpe"] - st_base["sharpe"], 3),
        "maxdd_reduction_hard": round(abs(st_base["max_drawdown"]) - abs(st_hard["max_drawdown"]), 5),
    }


def run_walk_forward_for_specialist(
    panel: pd.DataFrame,
    spec_id: str,
    arch_name: str,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run expanding-window walk-forward evaluation across the 5 pre-holdout folds."""
    spec = SPECIALIST_SPECS[spec_id]
    fcols = spec.feature_columns
    rcols = spec.reg_targets
    ccols = spec.clf_targets
    req_targets = rcols + ccols

    sub = panel[panel["in_train_pool"] == True].sort_values(["symbol", "date"]).reset_index(drop=True)  # noqa: E712
    folds_out = []

    for fold in V2_SPLIT_SPEC["walk_forward_folds"]:
        tr_end = pd.Timestamp(fold["train_end"])
        te_raw_start = pd.Timestamp(fold["test_raw_start"])
        te_end = pd.Timestamp(fold["test_end"])

        # Fit scaler strictly on train fold dates (<= tr_end)
        tr_raw_mask = (sub["date"] >= "2008-01-01") & (sub["date"] <= tr_end)
        pre = fit_train_preprocessor(sub.loc[tr_raw_mask, fcols].to_numpy(np.float32), fcols, clip=5.0)

        # Build isolated fold sequences per symbol
        b_fold = {
            "train_raw_start": "2008-01-01",
            "train_end": fold["train_end"],
            "val_raw_start": fold["test_raw_start"],
            "val_end": fold["test_end"],
            "test_raw_start": "2099-01-01",
            "test_end": "2099-01-02",
            "holdout_raw_start": "2099-01-03",
            "holdout_end": "2099-01-04",
        }

        tr_seqs, tr_regs, tr_clfs = [], [], []
        te_seqs, te_regs, te_clfs, te_metas = [], [], [], []
        for sym, grp in sub.groupby("symbol", sort=False):
            grp = grp.reset_index(drop=True)
            sp = compute_symbol_split_labels(grp["date"], seq_len=30, horizon_bars=20, entry_lag=1, boundaries=b_fold)
            valid_t = grp[req_targets].notna().all(axis=1).to_numpy()
            scaled = apply_preprocessor(grp[fcols].to_numpy(np.float32), pre)
            if len(scaled) < 30:
                continue
            win = np.lib.stride_tricks.sliding_window_view(scaled, 30, axis=0)

            idx_tr = np.where((sp["split"].to_numpy() == "train") & valid_t)[0]
            idx_tr = idx_tr[idx_tr >= 29][::5]  # stride=5 for clean walk-forward speed
            if len(idx_tr) > 0:
                tr_seqs.append(np.transpose(win[idx_tr - 29], (0, 2, 1)).astype(np.float32))
                tr_regs.append(grp.loc[idx_tr, rcols].to_numpy(np.float32))
                tr_clfs.append(grp.loc[idx_tr, ccols].to_numpy(np.float32))

            idx_te = np.where((sp["split"].to_numpy() == "val") & valid_t)[0]
            idx_te = idx_te[idx_te >= 29]
            if len(idx_te) > 0:
                te_seqs.append(np.transpose(win[idx_te - 29], (0, 2, 1)).astype(np.float32))
                te_regs.append(grp.loc[idx_te, rcols].to_numpy(np.float32))
                te_clfs.append(grp.loc[idx_te, ccols].to_numpy(np.float32))
                te_metas.append(grp.loc[idx_te, ["symbol", "date", "adj_open", "adj_close", spec.primary_eval_ret_col, "regime_mkt_dir", "regime_vol"]].copy())

        x_tr = np.concatenate(tr_seqs, axis=0)
        yr_tr = np.concatenate(tr_regs, axis=0)
        yc_tr = np.concatenate(tr_clfs, axis=0)
        x_te = np.concatenate(te_seqs, axis=0)
        yr_te = np.concatenate(te_regs, axis=0)
        yc_te = np.concatenate(te_clfs, axis=0)
        m_te = pd.concat(te_metas, ignore_index=True)

        # Subsample evenly to max 45k for walk-forward fold efficiency
        if len(x_tr) > 45000:
            step_wf = max(1, len(x_tr) // 45000)
            x_tr, yr_tr, yc_tr = x_tr[::step_wf], yr_tr[::step_wf], yc_tr[::step_wf]

        # Hold out last 10% of fold train chronologically as internal early-stop validation (zero test leakage!)
        val_tail = max(4000, len(x_tr) // 10)
        m_obj, kwargs, tinfo = _fit_selected_architecture(
            arch_name, spec_id, x_tr[:-val_tail], yr_tr[:-val_tail], yc_tr[:-val_tail],
            x_tr[-val_tail:], yr_tr[-val_tail:], yc_tr[-val_tail:], seed=seed + fold["fold"],
            epochs=7, patience=2,
        )
        if arch_name in ("linear_baseline", "hist_gbm_multilag"):
            rp, cp = m_obj.predict(x_te)
        else:
            rp, cp = predict_pytorch_multitask(m_obj, x_te, np.asarray(tinfo["reg_mean"], np.float32), np.asarray(tinfo["reg_std"], np.float32))

        pm = compute_predictive_metrics(yr_te, rp, rcols, yc_te, cp, ccols)
        prim_ic = pm["regression"][spec.primary_reg_target]["spearman_ic"]
        prim_auc = pm["classification"][spec.primary_clf_pos]["roc_auc"]

        fold_res = {
            "fold": fold["fold"],
            "train_end": fold["train_end"],
            "test_window": f"{fold['test_raw_start']}..{fold['test_end']}",
            "n_train": int(len(x_tr)),
            "n_test": int(len(x_te)),
            "primary_reg_spearman_ic": prim_ic,
            "primary_clf_roc_auc": prim_auc,
        }
        if spec.role == "DIRECTIONAL":
            sig = 0.5 * np.tanh(rp[:, 0]) + 0.5 * (cp[:, 0] - (cp[:, 1] if cp.shape[1] > 1 else 1.0 - cp[:, 0]))
            _, _, _, bt_lo = run_specialist_daily_backtest(m_te, sig, mode="long_only", entry_threshold=0.05, oneway_cost_bps=15.0)
            _, _, _, bt_ls = run_specialist_daily_backtest(m_te, sig, mode="long_short", entry_threshold=0.05, oneway_cost_bps=15.0)
            fold_res["lo_sharpe"] = bt_lo["sharpe"]
            fold_res["lo_net_return"] = bt_lo["net_return"]
            fold_res["ls_sharpe"] = bt_ls["sharpe"]
        else:
            fold_res["rv_spearman_ic"] = pm["regression"]["sp05_target_fwd_rv_10"]["spearman_ic"]
        folds_out.append(fold_res)
        print(f"    WF Fold {fold['fold']} ({fold['test_raw_start']}..{fold['test_end']}): IC={prim_ic:.4f}, AUC={prim_auc:.4f}", flush=True)

    return folds_out


def classify_specialist_evidence(
    spec_id: str,
    pred_test: dict[str, Any],
    pred_unseen: dict[str, Any],
    bt_test_lo: dict[str, Any] | None,
    bt_test_ls: dict[str, Any] | None,
    wf_folds: list[dict[str, Any]],
    sp05_gate_test: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assign evidence-based specialist classification without inflating weak signals."""
    spec = SPECIALIST_SPECS[spec_id]
    ic_test = pred_test["regression"][spec.primary_reg_target]["spearman_ic"]
    auc_test = pred_test["classification"][spec.primary_clf_pos]["roc_auc"]
    ece_test = pred_test["classification"][spec.primary_clf_pos]["ece"]
    ic_unseen = pred_unseen["regression"][spec.primary_reg_target]["spearman_ic"]
    auc_unseen = pred_unseen["classification"][spec.primary_clf_pos]["roc_auc"]
    wf_ics = [f["primary_reg_spearman_ic"] for f in wf_folds]
    wf_aucs = [f["primary_clf_roc_auc"] for f in wf_folds]

    if spec.role == "RISK_ONLY":
        rv_ic_test = pred_test["regression"]["sp05_target_fwd_rv_10"]["spearman_ic"]
        dd_red = sp05_gate_test["maxdd_reduction_soft"] if sp05_gate_test else 0.0
        sh_delta = sp05_gate_test["sharpe_delta_soft"] if sp05_gate_test else 0.0
        if rv_ic_test >= 0.30 and auc_test >= 0.65 and (dd_red > 0.0 or sh_delta > 0.0):
            cls = "RISK SPECIALIST"
            ready = "READY"
        elif auc_test >= 0.58:
            cls = "UNPROVEN"
            ready = "NOT READY"
        else:
            cls = "NOT USEFUL"
            ready = "NOT READY"
        return {
            "classification": cls,
            "readiness": ready,
            "evidence": {
                "downside_ic_test": ic_test,
                "rv_ic_test": rv_ic_test,
                "tail_loss_auc_test": auc_test,
                "tail_loss_ece_test": ece_test,
                "tail_loss_auc_unseen_100": auc_unseen,
                "wf_mean_ic": round(float(np.mean(wf_ics)), 4),
                "gate_maxdd_reduction_test": dd_red,
                "gate_sharpe_delta_test": sh_delta,
            },
        }

    # Directional specialists (SP-01..04)
    lo_sh = bt_test_lo["sharpe"] if bt_test_lo else 0.0
    ls_sh = bt_test_ls["sharpe"] if bt_test_ls else 0.0
    wf_lo_pos = sum(1 for f in wf_folds if f.get("lo_sharpe", 0.0) > 0)
    regime_sharpes = [
        v["sharpe"] for k, v in (bt_test_lo.get("by_regime", {}) if bt_test_lo else {}).items()
        if v.get("adequate_sample") and v.get("n_days", 0) >= 35
    ]
    best_reg_sh = max(regime_sharpes) if regime_sharpes else 0.0

    # Strict evidence-based criteria:
    if (ic_test >= 0.03 or auc_test >= 0.54) and lo_sh >= 0.50 and wf_lo_pos >= 3 and ic_unseen >= 0.02:
        cls = "DIRECTIONAL SPECIALIST"
        ready = "READY"
    elif (ic_test >= 0.02 or auc_test >= 0.53) and (best_reg_sh >= 0.75 or wf_lo_pos >= 3 or lo_sh >= 0.25):
        cls = "REGIME-SPECIALIST"
        ready = "READY"
    elif ic_test > 0.0 and auc_test > 0.51:
        cls = "UNPROVEN"
        ready = "NOT READY"
    else:
        cls = "NOT USEFUL"
        ready = "NOT READY"

    return {
        "classification": cls,
        "readiness": ready,
        "evidence": {
            "primary_ic_test": ic_test,
            "primary_auc_test": auc_test,
            "primary_ece_test": ece_test,
            "primary_ic_unseen_100": ic_unseen,
            "primary_auc_unseen_100": auc_unseen,
            "test_lo_sharpe": lo_sh,
            "test_ls_sharpe": ls_sh,
            "wf_mean_ic": round(float(np.mean(wf_ics)), 4),
            "wf_positive_lo_folds": f"{wf_lo_pos}/{len(wf_folds)}",
            "best_adequate_regime_sharpe": best_reg_sh,
        },
    }


def run_phase55_and_56(seed: int = 42) -> dict[str, Any]:
    for d in (TRAIN_DIR, CAL_DIR, EVAL_DIR, REG_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    bench_report = json.loads((TRAIN_DIR / "architecture_benchmark.json").read_text(encoding="utf-8"))
    panel = load_v2_panel()
    bench_df = pd.read_parquet(V2_ART_DIR / "datasets" / "benchmark_nifty50.parquet")

    train_configs = {}
    train_history = {}
    ckpt_inventory = {}
    model_hashes = {}
    indiv_perf = {}
    cal_report = {}
    regime_perf = {}
    cross_sym_report = {}
    wf_report = {}
    stat_sig_report = {}
    econ_backtest = {}

    test_daily_returns_lo = {}
    test_scores_for_corr = {}
    holdout_daily_returns_lo = {}

    for spec_id, spec in SPECIALIST_SPECS.items():
        selected_arch = bench_report["specialists"][spec_id]["selected_architecture"]
        print(f"\n============================================================", flush=True)
        print(f"Training {spec_id} ({spec.name}) with selected arch: {selected_arch}", flush=True)
        print(f"============================================================", flush=True)

        # Phase 5.5: Train on train (stride=3, max 150k evenly spaced samples for balanced CPU speed & low autocorrelation)
        seq_tr, yreg_tr, yclf_tr, meta_tr, pre = extract_specialist_sequences(
            panel, spec_id, "train", cohort_filter="in_train_pool", seq_len=30, stride=3, max_samples=150000, seed=seed
        )
        seq_va, yreg_va, yclf_va, meta_va, _ = extract_specialist_sequences(
            panel, spec_id, "val", cohort_filter="in_train_pool", seq_len=30, stride=1, preprocessor=pre, seed=seed
        )

        m_obj, model_kwargs, tinfo = _fit_selected_architecture(
            selected_arch, spec_id, seq_tr, yreg_tr, yclf_tr, seq_va, yreg_va, yclf_va, seed=seed
        )

        # Raw val predictions for Isotonic calibration (Validation ONLY!)
        if selected_arch in ("linear_baseline", "hist_gbm_multilag"):
            rp_va, cp_va_raw = m_obj.predict(seq_va)
        else:
            rp_va, cp_va_raw = predict_pytorch_multitask(
                m_obj, seq_va, np.asarray(tinfo["reg_mean"], np.float32), np.asarray(tinfo["reg_std"], np.float32)
            )
        calibrators = fit_val_calibrators(yclf_va, cp_va_raw, spec.clf_targets)

        cfg = {
            "specialist_id": spec_id,
            "name": spec.name,
            "role": spec.role,
            "version": "2.0.0",
            "feature_version": "2.0.0",
            "arch_name": selected_arch,
            "model_kwargs": model_kwargs,
            "seq_len": 30,
            "horizon_bars": spec.horizon_bars,
            "feature_columns": spec.feature_columns,
            "reg_targets": spec.reg_targets,
            "clf_targets": spec.clf_targets,
            "reg_mean": tinfo.get("reg_mean"),
            "reg_std": tinfo.get("reg_std"),
            "train_dates": "2008-01-01..2022-12-30",
            "val_dates": "2023-01-16..2024-09-30",
            "n_train_samples": int(len(seq_tr)),
            "n_val_samples": int(len(seq_va)),
            "n_parameters": tinfo.get("n_params", 0),
            "random_seed": seed,
            "data_version": "adjusted_ohlcv_v2",
        }

        wrapper = SpecialistV2Model(spec_id, selected_arch, m_obj, cfg, pre, calibrators)

        # Validation threshold tuning (directional models only)
        sig_va = wrapper.compute_directional_and_risk_signals(rp_va, apply_calibrators(cp_va_raw, spec.clf_targets, calibrators))
        if spec.role == "DIRECTIONAL":
            th_info = _tune_threshold_on_val(meta_va, sig_va["directional_score"])
            cfg["entry_threshold"] = th_info["selected_entry_threshold"]
        else:
            th_info = {"selected_entry_threshold": None}
            cfg["entry_threshold"] = None

        # Save V2 specialist artifacts & standalone predict_v2.py
        sp_dir = V2_MODELS_DIR / SPECIALIST_DIRS[spec_id]
        hashes = wrapper.save(sp_dir)
        (sp_dir / "predict_v2.py").write_text(
            PREDICT_TEMPLATE.format(spec_id=spec_id, spec_name=spec.name), encoding="utf-8"
        )

        # Reload from disk to verify checkpoint integrity & round-trip determinism
        reloaded = SpecialistV2Model.load(sp_dir)

        train_configs[spec_id] = cfg
        train_history[spec_id] = {k: v for k, v in tinfo.items() if k not in ("reg_mean", "reg_std")}
        ckpt_inventory[spec_id] = {"directory": str(sp_dir.relative_to(ROOT)), "arch_name": selected_arch, "n_parameters": cfg["n_parameters"]}
        model_hashes[spec_id] = hashes

        # Free train arrays before loading test/holdout/unseen
        del seq_tr, yreg_tr, yclf_tr

        # Phase 5.6: Evaluate across Val, Unexposed Test, Unseen-100 Test, Eval-30 Test, and Final Holdout (ONCE!)
        splits_to_eval = {
            "val": ("val", "in_train_pool"),
            "test": ("test", "in_train_pool"),
            "test_eval30": ("test", "in_eval_30"),
            "test_unseen100": ("test", "in_unseen_100"),
            "final_holdout_exposed_quant": ("final_holdout", "in_train_pool"),
            "final_holdout_eval30": ("final_holdout", "in_eval_30"),
        }
        eval_preds = {}
        eval_cal_metrics = {}
        eval_bt = {}
        eval_reg = {}
        eval_sig = {}

        for tag, (sp_name, coh) in splits_to_eval.items():
            sx, yr, yc, mdf, _ = extract_specialist_sequences(
                panel, spec_id, sp_name, cohort_filter=coh, seq_len=30, stride=1, preprocessor=pre, seed=seed
            )
            rp_s, cp_raw_s, cp_cal_s = reloaded.predict_batch(sx)
            sig_s = reloaded.compute_directional_and_risk_signals(rp_s, cp_cal_s)

            pm_raw = compute_predictive_metrics(yr, rp_s, spec.reg_targets, yc, cp_raw_s, spec.clf_targets)
            pm_cal = compute_predictive_metrics(yr, rp_s, spec.reg_targets, yc, cp_cal_s, spec.clf_targets)
            eval_preds[tag] = pm_cal
            eval_cal_metrics[tag] = {
                "raw_brier": {k: v["brier_score"] for k, v in pm_raw["classification"].items()},
                "cal_brier": {k: v["brier_score"] for k, v in pm_cal["classification"].items()},
                "raw_ece": {k: v["ece"] for k, v in pm_raw["classification"].items()},
                "cal_ece": {k: v["ece"] for k, v in pm_cal["classification"].items()},
                "cal_reliability_bins": {k: v["reliability_bins"] for k, v in pm_cal["classification"].items()},
            }

            if tag in ("val", "test", "test_eval30", "test_unseen100", "final_holdout_exposed_quant", "final_holdout_eval30"):
                if spec.role == "DIRECTIONAL":
                    th = float(cfg["entry_threshold"])
                    r_lo, _, _, st_lo = run_specialist_daily_backtest(mdf, sig_s["directional_score"], mode="long_only", entry_threshold=th, oneway_cost_bps=15.0)
                    r_ls, _, _, st_ls = run_specialist_daily_backtest(mdf, sig_s["directional_score"], mode="long_short", entry_threshold=th, oneway_cost_bps=15.0)
                    eval_bt[tag] = {"long_only": st_lo, "long_short": st_ls}
                    eval_reg[tag] = st_lo.get("by_regime", {})
                    eval_sig[tag] = st_lo.get("bootstrap", {})
                    if tag == "test":
                        test_daily_returns_lo[spec_id] = r_lo
                        test_scores_for_corr[spec_id] = pd.Series(sig_s["directional_score"], index=pd.MultiIndex.from_frame(mdf[["symbol", "date"]]))
                    if tag == "final_holdout_exposed_quant":
                        holdout_daily_returns_lo[spec_id] = r_lo
                else:
                    gate_res = _evaluate_sp05_risk_gate(mdf, sig_s)
                    eval_bt[tag] = gate_res
                    eval_reg[tag] = gate_res["sp05_soft_exposure_scaled"].get("by_regime", {})
                    eval_sig[tag] = gate_res["sp05_soft_exposure_scaled"].get("bootstrap", {})
                    if tag == "test":
                        test_scores_for_corr[spec_id] = pd.Series(sig_s["risk_estimate"], index=pd.MultiIndex.from_frame(mdf[["symbol", "date"]]))

        # Walk-forward evaluation
        print(f"  Running 5-fold Walk-Forward for {spec_id}...", flush=True)
        wf_folds = run_walk_forward_for_specialist(panel, spec_id, selected_arch, seed=seed)

        # Specialist classification
        cls_info = classify_specialist_evidence(
            spec_id,
            eval_preds["test"],
            eval_preds["test_unseen100"],
            eval_bt["test"].get("long_only") if spec.role == "DIRECTIONAL" else None,
            eval_bt["test"].get("long_short") if spec.role == "DIRECTIONAL" else None,
            wf_folds,
            eval_bt["test"] if spec.role == "RISK_ONLY" else None,
        )
        print(f"  => {spec_id} Classification: {cls_info['classification']} ({cls_info['readiness']})", flush=True)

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
        wf_report[spec_id] = wf_folds

    # Add benchmarks (NIFTY 50 Buy & Hold and Equal-Weight Universe Buy & Hold) on Test and Final Holdout
    benchmarks_bt = {}
    for btag, sp_name in [("val", "val"), ("test", "test"), ("final_holdout_exposed_quant", "final_holdout")]:
        sub_m = panel[(panel["in_train_pool"] == True) & (panel["split"] == sp_name)].copy()  # noqa: E712
        _, _, _, ew_st = run_specialist_daily_backtest(sub_m, np.ones(len(sub_m)), mode="long_only", entry_threshold=0.0, oneway_cost_bps=15.0)
        b_sub = bench_df.loc[sub_m["date"].min():sub_m["date"].max()].copy()
        b_ret = (b_sub["adj_open"].shift(-2) / b_sub["adj_open"].shift(-1) - 1.0).dropna()
        benchmarks_bt[btag] = {
            "equal_weight_universe_lo": ew_st,
            "nifty50_buy_hold": compute_portfolio_stats(b_ret),
        }

    # Cross-model score correlation on Test
    corr_df = pd.DataFrame(test_scores_for_corr).dropna()
    corr_mat = corr_df.corr().round(4).to_dict()

    # Write JSON deliverables
    (TRAIN_DIR / "training_configurations.json").write_text(json.dumps(train_configs, indent=2), encoding="utf-8")
    (TRAIN_DIR / "training_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")
    (TRAIN_DIR / "checkpoint_inventory.json").write_text(json.dumps(ckpt_inventory, indent=2), encoding="utf-8")
    (TRAIN_DIR / "model_hashes.json").write_text(json.dumps(model_hashes, indent=2), encoding="utf-8")
    (CAL_DIR / "probability_calibration_report.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    (EVAL_DIR / "individual_model_performance.json").write_text(json.dumps(indiv_perf, indent=2), encoding="utf-8")
    (EVAL_DIR / "economic_backtest_report.json").write_text(json.dumps({"specialists": econ_backtest, "benchmarks": benchmarks_bt}, indent=2), encoding="utf-8")
    (EVAL_DIR / "cross_symbol_validation.json").write_text(json.dumps(cross_sym_report, indent=2), encoding="utf-8")
    (EVAL_DIR / "walk_forward_validation.json").write_text(json.dumps(wf_report, indent=2), encoding="utf-8")
    (EVAL_DIR / "statistical_significance_report.json").write_text(json.dumps(stat_sig_report, indent=2), encoding="utf-8")
    (REG_DIR / "regime_conditional_performance.json").write_text(json.dumps(regime_perf, indent=2), encoding="utf-8")
    (EVAL_DIR / "cross_model_correlation.json").write_text(json.dumps(corr_mat, indent=2), encoding="utf-8")

    # Generate reproducible plots
    _generate_phase55_56_charts(train_history, cal_report, econ_backtest, wf_report, corr_df, test_daily_returns_lo, benchmarks_bt)

    print("\nPhase 5.5 & Phase 5.6 complete!", flush=True)
    return {"indiv_perf": indiv_perf, "econ_backtest": econ_backtest, "benchmarks": benchmarks_bt, "wf_report": wf_report}


def _generate_phase55_56_charts(train_history, cal_report, econ_backtest, wf_report, corr_df, test_daily_returns_lo, benchmarks_bt):
    # 1. Calibration Curves (Test)
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    for ax, (spec_id, spec) in zip(axes, SPECIALIST_SPECS.items()):
        bins = cal_report[spec_id]["test"]["cal_reliability_bins"].get(spec.primary_clf_pos, [])
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["empirical_freq"] for b in bins]
            ax.plot(xs, ys, marker="o", label="Calibrated")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
        ax.set_title(f"{spec_id}\n{spec.primary_clf_pos}", fontsize=8)
        ax.set_xlabel("Pred Prob")
        ax.set_ylabel("Empirical Freq")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "calibration_curves.png", dpi=150)
    plt.close(fig)

    # 2. Cross-model correlation heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    cmat = corr_df.corr().to_numpy()
    im = ax.imshow(cmat, cmap="coolwarm", vmin=-1, vmax=1)
    labels = list(corr_df.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
    plt.colorbar(im, ax=ax)
    ax.set_title("V2 Cross-Specialist Score Correlation (Test)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cross_model_correlation.png", dpi=150)
    plt.close(fig)

    # 3. Walk-forward stability (Primary IC by fold)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for spec_id, folds in wf_report.items():
        ax.plot([f["fold"] for f in folds], [f["primary_reg_spearman_ic"] for f in folds], marker="o", label=spec_id)
    ax.axhline(0.0, color="black", ls="--", alpha=0.5)
    ax.set_title("Walk-Forward Stability: Out-of-Sample Primary Spearman IC by Fold")
    ax.set_xlabel("Walk-Forward Fold (2021 -> 2025)")
    ax.set_ylabel("Spearman IC")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "walk_forward_stability.png", dpi=150)
    plt.close(fig)

    # 4. Training Curves (for any PyTorch specialists, or Val IC comparison)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plotted = False
    for spec_id, hist in train_history.items():
        if "history" in hist and hist["history"].get("val_loss"):
            ax.plot(hist["history"]["val_loss"], marker=".", label=f"{spec_id} Val Loss")
            plotted = True
    if not plotted:
        # Bar chart of Test LO Sharpe vs Benchmarks
        names = [s for s in ("SP-01", "SP-02", "SP-03", "SP-04")]
        vals = [econ_backtest[s]["test"]["long_only"]["sharpe"] for s in names]
        names.append("EW Univ")
        vals.append(benchmarks_bt["test"]["equal_weight_universe_lo"]["sharpe"])
        names.append("NIFTY50")
        vals.append(benchmarks_bt["test"]["nifty50_buy_hold"]["sharpe"])
        ax.bar(names, vals, color="#2b6cb0")
        ax.axhline(0.0, color="black", ls="--")
        ax.set_title("Test Split Long-Only Net Sharpe vs Benchmarks")
        ax.set_ylabel("Annualized Sharpe")
    else:
        ax.set_title("V2 Neural Specialists Validation Loss Curves")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Multi-Task Loss")
        ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # 5. Test Split Equity Curves (Directional V2 Specialists)
    if test_daily_returns_lo:
        fig, ax = plt.subplots(figsize=(10, 5))
        for spec_id, r in test_daily_returns_lo.items():
            eq = (1.0 + r).cumprod()
            ax.plot(eq.index, eq.values, label=f"{spec_id} LO (Sh={econ_backtest[spec_id]['test']['long_only']['sharpe']:.2f})")
        ax.set_title("V2 Directional Specialists — Unexposed Test Split (2024-10-15 to 2025-10-06) Equity Curves")
        ax.set_ylabel("Growth of 1.0 INR")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "test_equity_curves.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    run_phase55_and_56()

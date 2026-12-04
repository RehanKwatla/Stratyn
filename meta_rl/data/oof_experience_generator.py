"""Phase 2 & 3: Leakage-Free OOF + Frozen ML V2 Hybrid Experience Dataset Generator.

- Generates strictly out-of-fold (OOF) ML V2 predictions for PPO Train (2018-2022) and Val (2023-2024-09)
  using temporary chronological fold models trained ONLY on in_train_pool <= fold_train_end,
  WITHOUT modifying any protected checkpoint under trained_agents_v2/.
- Uses the ACTUAL frozen hash-verified trained_agents_v2/ checkpoints for Unexposed Test (2024-10-15..2025-10-06)
  and Previously Exposed Holdout (2025-10-21..2026-10-23).
- Marks Quant experts QP-01..QP-04 explicitly invalid (valid=False) when quant_layer/ is absent.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from meta_rl.experts.adapter_registry import ExpertRegistry
from meta_rl.experts.quant_adapters import AuthenticQuantAdapter, _format_quant_df
from trained_agents_v2.common.architectures import (
    GRUMultiTaskNet,
    LinearMultiTaskModel,
    predict_pytorch_multitask,
    train_pytorch_multitask,
)
from trained_agents_v2.common.data_loader import load_v2_panel
from trained_agents_v2.common.evaluation import fit_val_calibrators
from trained_agents_v2.common.specialist_model import SpecialistV2Model
from trained_agents_v2.common.specs import SPECIALIST_DIRS, SPECIALIST_SPECS


def compute_causal_trail_ret_20_series(
    proposed_dir: pd.Series | np.ndarray,
    exec_ret_1d: pd.Series | np.ndarray,
    window: int = 20,
    min_periods: int = 5,
    lag: int = 2,
) -> pd.Series:
    """Compute causal trailing mean counterfactual 1-bar return for one symbol's chronological series.

    At decision bar t:
      cf_ret_1d[k] = (1.0 if proposed_dir[k] > 0 else 0.0) * exec_ret_1d[k]
      causal_trail_ret_20[t] = mean(cf_ret_1d[t - lag - window + 1 : t - lag + 1])
    with `min_periods=5` and `fillna(0.0)` (decimal return units).
    Because `exec_ret_1d[k] = adj_open[k+2] / adj_open[k+1] - 1.0`, `lag=2` guarantees
    that at bar t only `adj_open[<= t]` is used (zero future leakage).
    """
    p_dir = np.asarray(proposed_dir, dtype=np.float64)
    e_ret = pd.Series(np.asarray(exec_ret_1d, dtype=np.float64)).fillna(0.0)
    e_ret = e_ret.where(np.isfinite(e_ret), 0.0)
    pos_w = np.where(np.isfinite(p_dir) & (p_dir > 0.0), 1.0, 0.0)
    cf_1d = pd.Series(pos_w * e_ret.to_numpy(dtype=np.float64))
    if isinstance(proposed_dir, pd.Series):
        cf_1d.index = proposed_dir.index
    return cf_1d.shift(lag).rolling(window, min_periods=min_periods).mean().fillna(0.0).astype(np.float32)


def compute_causal_trail_ret_20_at_last(
    adj_open: pd.Series | np.ndarray,
    proposed_dir: pd.Series | np.ndarray,
    window: int = 20,
    min_periods: int = 5,
    lag: int = 2,
) -> float:
    """Point-in-time scalar `causal_trail_ret_20` at the final bar of `adj_open` (decimal units).

    Strictly uses only `adj_open` up to the final bar (`t = len - 1`), because `exec_ret_1d[k]`
    for `k <= t - 2` only references `adj_open[k + 1]` and `adj_open[k + 2]` (both `<= adj_open[t]`).
    Returns `0.0` when fewer than `min_periods + lag` bars exist or values are non-finite.
    """
    ao = pd.Series(np.asarray(adj_open, dtype=np.float64))
    p_dir = np.asarray(proposed_dir, dtype=np.float64)
    n = min(len(ao), len(p_dir))
    if n < min_periods + lag:
        return 0.0
    ao = ao.iloc[-n:].reset_index(drop=True)
    p_dir = p_dir[-n:]
    ao = ao.where(np.isfinite(ao) & (ao > 0.0), np.nan)
    exec_ret_1d = (ao.shift(-2) / ao.shift(-1) - 1.0).clip(-0.30, 0.30)
    trail_s = compute_causal_trail_ret_20_series(p_dir, exec_ret_1d, window=window, min_periods=min_periods, lag=lag)
    val = float(trail_s.iloc[-1])
    return val if np.isfinite(val) else 0.0
from trained_agents_v2.common.splits import apply_preprocessor, compute_symbol_split_labels, fit_train_preprocessor

ROOT = Path(__file__).resolve().parents[2]
META_DATA_DIR = ROOT / "data" / "meta_rl"
META_ART_DIR = ROOT / "artifacts" / "meta_rl"

# Chronological expanding OOF folds covering 2018-2024 (strictly before Unexposed Test 2024-10-15)
OOF_FOLDS = [
    {"fold": "oof_2018", "train_end": "2017-12-15", "pred_raw_start": "2018-01-01", "pred_end": "2018-12-31"},
    {"fold": "oof_2019", "train_end": "2018-12-14", "pred_raw_start": "2019-01-01", "pred_end": "2019-12-31"},
    {"fold": "oof_2020", "train_end": "2019-12-16", "pred_raw_start": "2020-01-01", "pred_end": "2020-12-31"},
    {"fold": "oof_2021", "train_end": "2020-12-15", "pred_raw_start": "2021-01-01", "pred_end": "2021-12-31"},
    {"fold": "oof_2022", "train_end": "2021-12-15", "pred_raw_start": "2022-01-01", "pred_end": "2022-12-30"},
    {"fold": "oof_2023", "train_end": "2022-12-15", "pred_raw_start": "2023-01-02", "pred_end": "2023-12-29"},
    {"fold": "oof_2024", "train_end": "2023-12-15", "pred_raw_start": "2024-01-01", "pred_end": "2024-09-30"},
]

META_SPLITS = {
    "train": ("2018-02-15", "2022-12-30"),             # OOF 2018-2022
    "val": ("2023-01-16", "2024-09-30"),               # OOF 2023-2024-09
    "test": ("2024-10-15", "2025-10-06"),              # Frozen ML V2 checkpoints (Unexposed)
    "final_holdout": ("2025-10-21", "2026-10-23"),     # Frozen ML V2 checkpoints (Previously Exposed Quant Window)
}

CONTEXT_FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60",
    "rsi_14", "macd_pct", "macd_hist_pct",
    "close_ema20", "close_ema50", "ema20_ema50", "close_sma200",
    "adx_14", "di_diff", "atr_pct", "rv_20", "rv_60",
    "bb_width_20", "vol_ratio_20", "vol_z_60", "log_turnover_20",
    "rel_strength_20", "bench_ret_20", "bench_rv_20", "bench_dd_60",
    "efficiency_ratio_20", "skew_20", "down_vol_20",
]


def _fit_temp_fold_specialist(
    spec_id: str,
    arch_name: str,
    x_tr: np.ndarray,
    yr_tr: np.ndarray,
    yc_tr: np.ndarray,
    seed: int = 42,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    spec = SPECIALIST_SPECS[spec_id]
    val_tail = max(3000, len(x_tr) // 10)
    x_t, yr_t, yc_t = x_tr[:-val_tail], yr_tr[:-val_tail], yc_tr[:-val_tail]
    x_v, yr_v, yc_v = x_tr[-val_tail:], yr_tr[-val_tail:], yc_tr[-val_tail:]

    if arch_name == "linear_baseline":
        m = LinearMultiTaskModel(spec.reg_targets, spec.clf_targets, alpha=50.0, c_reg=0.2)
        tinfo = m.fit(x_t, yr_t, yc_t, x_v, yr_v, yc_v)
        rp_v, cp_v = m.predict(x_v)
        cals = fit_val_calibrators(yc_v, cp_v, spec.clf_targets)
        return m, {"reg_mean": None, "reg_std": None}, cals

    # gru_multitask
    kwargs = {"hidden": 64, "num_layers": 2, "dropout": 0.25}
    net = GRUMultiTaskNet(x_tr.shape[2], yr_tr.shape[1], yc_tr.shape[1], **kwargs)
    net, tinfo = train_pytorch_multitask(
        net, x_t, yr_t, yc_t, x_v, yr_v, yc_v,
        epochs=8, batch_size=1024, lr=1e-3, weight_decay=5e-4, patience=2, noise_std=0.03, seed=seed,
    )
    rm = np.asarray(tinfo["reg_mean"], dtype=np.float32)
    rs = np.asarray(tinfo["reg_std"], dtype=np.float32)
    rp_v, cp_v = predict_pytorch_multitask(net, x_v, rm, rs)
    cals = fit_val_calibrators(yc_v, cp_v, spec.clf_targets)
    return net, {"reg_mean": rm.tolist(), "reg_std": rs.tolist(), "model_kwargs": kwargs}, cals


def _compute_quant_symbol_signals(args: tuple[str, pd.DataFrame, list[Any]]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Worker: compute causal QP-01..QP-04 outputs for one eval_30 symbol without duplicating DataFrame parsing."""
    sym, grp_ev, target_dates_list = args
    grp_ev = grp_ev.sort_values("date").reset_index(drop=True)
    qdf_full = _format_quant_df(grp_ev)
    date_to_pos = {pd.Timestamp(d): i for i, d in enumerate(grp_ev["date"].to_numpy())}
    adapters = {qid: AuthenticQuantAdapter(qid) for qid in ("QP-01", "QP-02", "QP-03", "QP-04")}

    n_rows = len(target_dates_list)
    cols: dict[str, Any] = {}
    for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
        q = qid.lower().replace("-", "_")
        cols[f"{q}_valid"] = np.zeros(n_rows, dtype=bool)
        cols[f"{q}_dir_score"] = np.zeros(n_rows, dtype=np.float32)
        cols[f"{q}_confidence"] = np.zeros(n_rows, dtype=np.float32)
        cols[f"{q}_expected_return"] = np.zeros(n_rows, dtype=np.float32)
        cols[f"{q}_uncertainty"] = np.ones(n_rows, dtype=np.float32)
        cols[f"{q}_proposed_dir"] = np.zeros(n_rows, dtype=np.int8)
        cols[f"{q}_provenance"] = ["none"] * n_rows

    for row_i, d in enumerate(target_dates_list):
        pos = date_to_pos.get(pd.Timestamp(d))
        if pos is None or pos < 252:
            continue
        hist_slice = qdf_full.iloc[max(0, pos - 300) : pos + 1]
        for qid, q_adp in adapters.items():
            q = qid.lower().replace("-", "_")
            if not q_adp._available or q_adp._strategy is None:
                continue
            try:
                sig = q_adp._strategy.generate_signal(hist_slice, symbol=sym)
                if getattr(sig, "valid", False):
                    dir_raw = getattr(sig.direction, "value", str(sig.direction))
                    dval = int(dir_raw == "LONG") - int(dir_raw == "SHORT")
                    risk_est = float(getattr(sig, "estimated_risk", 0.05) or 0.05)
                    cols[f"{q}_valid"][row_i] = True
                    cols[f"{q}_dir_score"][row_i] = np.float32(max(-1.0, min(1.0, sig.signed_strength)))
                    cols[f"{q}_confidence"][row_i] = np.float32(max(0.0, min(1.0, sig.confidence)))
                    cols[f"{q}_expected_return"][row_i] = np.float32(sig.expected_return)
                    cols[f"{q}_uncertainty"][row_i] = np.float32(max(0.0, min(1.0, risk_est * 5.0)))
                    cols[f"{q}_proposed_dir"][row_i] = np.int8(dval)
                    cols[f"{q}_provenance"][row_i] = "authentic_quant_causal"
                else:
                    cols[f"{q}_provenance"][row_i] = "authentic_quant_invalid_warmup_or_quality"
            except Exception:
                cols[f"{q}_provenance"][row_i] = "authentic_quant_error"
    return sym, cols


def generate_hybrid_experience_dataset(seed: int = 42) -> Path:
    t0 = time.time()
    META_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (META_ART_DIR / "datasets").mkdir(parents=True, exist_ok=True)

    panel = load_v2_panel()
    registry = ExpertRegistry()
    reg_status = registry.verify_all()
    print("Expert registry status: quant_ready =", reg_status["quant_ready"], "| ml_v2_ready =", reg_status["ml_v2_ready"], flush=True)

    # Target universe: stratified_eval_30 (all 30 stocks have clean history 2018-2026)
    eval30_df = panel[panel["in_eval_30"] == True].sort_values(["symbol", "date"]).reset_index(drop=True)  # noqa: E712
    train_pool_df = panel[panel["in_train_pool"] == True].sort_values(["symbol", "date"]).reset_index(drop=True)  # noqa: E712

    # Base frame for eval_30 from 2018-01-01 to 2026-10-23
    base = eval30_df[eval30_df["date"] >= "2018-01-01"].copy().reset_index(drop=True)
    base["next_open"] = base.groupby("symbol")["adj_open"].shift(-1)
    base["next2_open"] = base.groupby("symbol")["adj_open"].shift(-2)
    base["exec_ret_1d"] = (base["next2_open"] / base["next_open"] - 1.0).clip(-0.30, 0.30)

    # Initialize prediction columns for all 8 directional + 1 risk specialist
    for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
        q = qid.lower().replace("-", "_")
        base[f"{q}_valid"] = False
        base[f"{q}_dir_score"] = np.float32(0.0)
        base[f"{q}_confidence"] = np.float32(0.0)
        base[f"{q}_expected_return"] = np.float32(0.0)
        base[f"{q}_uncertainty"] = np.float32(1.0)
        base[f"{q}_proposed_dir"] = np.int8(0)

    for sid in ("SP-01", "SP-02", "SP-03", "SP-04"):
        s = sid.lower().replace("-", "_")
        base[f"{s}_valid"] = False
        base[f"{s}_dir_score"] = np.float32(0.0)
        base[f"{s}_confidence"] = np.float32(0.0)
        base[f"{s}_expected_return"] = np.float32(0.0)
        base[f"{s}_uncertainty"] = np.float32(1.0)
        base[f"{s}_proposed_dir"] = np.int8(0)
        base[f"{s}_provenance"] = "none"

    base["sp_05_valid"] = False
    base["sp_05_downside_risk"] = np.float32(0.05)
    base["sp_05_volatility_forecast"] = np.float32(0.25)
    base["sp_05_tail_loss_prob"] = np.float32(0.5)
    base["sp_05_high_vol_prob"] = np.float32(0.5)
    base["sp_05_uncertainty"] = np.float32(1.0)
    base["sp_05_trade_suitability"] = np.float32(0.5)
    base["sp_05_provenance"] = "none"

    oof_provenance = {}

    # 1. Generate OOF predictions for 2018-2024 (and Frozen Checkpoint predictions for 2024-10..2026-10)
    for spec_id, spec in SPECIALIST_SPECS.items():
        frozen_adapter = registry.directional_adapters[spec_id] if spec_id != "SP-05" else registry.risk_adapter
        frozen_model: SpecialistV2Model = frozen_adapter.model
        arch_name = frozen_model.arch_name
        fcols = spec.feature_columns
        rcols = spec.reg_targets
        ccols = spec.clf_targets
        req_targets = rcols + ccols
        raw_th = frozen_model.config.get("entry_threshold")
        entry_th = float(raw_th) if raw_th is not None else 0.05
        s_pref = spec_id.lower().replace("-", "_")

        cache_cols = (
            [
                f"{s_pref}_valid", f"{s_pref}_dir_score", f"{s_pref}_confidence",
                f"{s_pref}_expected_return", f"{s_pref}_uncertainty",
                f"{s_pref}_proposed_dir", f"{s_pref}_provenance",
            ]
            if spec_id != "SP-05"
            else [
                "sp_05_valid", "sp_05_downside_risk", "sp_05_volatility_forecast",
                "sp_05_tail_loss_prob", "sp_05_high_vol_prob",
                "sp_05_uncertainty", "sp_05_trade_suitability", "sp_05_provenance",
            ]
        )
        cache_pq = META_DATA_DIR / f"_oof_cache_{s_pref}.parquet"
        cache_js = META_DATA_DIR / f"_oof_cache_{s_pref}.json"
        if cache_pq.exists() and cache_js.exists():
            cached = pd.read_parquet(cache_pq)
            if len(cached) == len(base) and all(c in cached.columns for c in cache_cols):
                for c in cache_cols:
                    base[c] = cached[c].to_numpy()
                oof_provenance[spec_id] = json.loads(cache_js.read_text(encoding="utf-8"))
                print(f"\nLoaded cached OOF + Frozen predictions for {spec_id} ({arch_name}).", flush=True)
                continue

        print(f"\nGenerating OOF + Frozen predictions for {spec_id} ({arch_name})...", flush=True)
        oof_provenance[spec_id] = []

        # A. Expanding OOF folds 2018..2024-09
        for f_idx, fold in enumerate(OOF_FOLDS):
            tr_end = pd.Timestamp(fold["train_end"])
            p_start = pd.Timestamp(fold["pred_raw_start"])
            p_end = pd.Timestamp(fold["pred_end"])

            tr_mask_raw = (train_pool_df["date"] >= "2008-01-01") & (train_pool_df["date"] <= tr_end)
            pre_f = fit_train_preprocessor(train_pool_df.loc[tr_mask_raw, fcols].to_numpy(np.float32), fcols, clip=5.0)

            b_fold = {
                "train_raw_start": "2008-01-01",
                "train_end": fold["train_end"],
                "val_raw_start": fold["pred_raw_start"],
                "val_end": fold["pred_end"],
                "test_raw_start": "2099-01-01", "test_end": "2099-01-02",
                "holdout_raw_start": "2099-01-03", "holdout_end": "2099-01-04",
            }
            tr_seqs, tr_regs, tr_clfs = [], [], []
            for sym, grp in train_pool_df.groupby("symbol", sort=False):
                grp = grp.reset_index(drop=True)
                sp = compute_symbol_split_labels(grp["date"], seq_len=30, horizon_bars=20, entry_lag=1, boundaries=b_fold)
                vt = grp[req_targets].notna().all(axis=1).to_numpy()
                sc = apply_preprocessor(grp[fcols].to_numpy(np.float32), pre_f)
                if len(sc) < 30:
                    continue
                win = np.lib.stride_tricks.sliding_window_view(sc, 30, axis=0)
                idx_tr = np.where((sp["split"].to_numpy() == "train") & vt)[0]
                idx_tr = idx_tr[idx_tr >= 29][::4]
                if len(idx_tr) > 0:
                    tr_seqs.append(np.transpose(win[idx_tr - 29], (0, 2, 1)).astype(np.float32))
                    tr_regs.append(grp.loc[idx_tr, rcols].to_numpy(np.float32))
                    tr_clfs.append(grp.loc[idx_tr, ccols].to_numpy(np.float32))

            x_tr = np.concatenate(tr_seqs, axis=0)
            yr_tr = np.concatenate(tr_regs, axis=0)
            yc_tr = np.concatenate(tr_clfs, axis=0)
            if len(x_tr) > 50000:
                step = max(1, len(x_tr) // 50000)
                x_tr, yr_tr, yc_tr = x_tr[::step], yr_tr[::step], yc_tr[::step]

            m_obj, extra_cfg, cals = _fit_temp_fold_specialist(spec_id, arch_name, x_tr, yr_tr, yc_tr, seed=seed + f_idx)
            temp_wrapper = SpecialistV2Model(
                spec_id, arch_name, m_obj,
                {**frozen_model.config, **extra_cfg},
                pre_f, cals,
            )

            # Predict causally on eval_30 rows in [p_start, p_end] (with 30-bar sequence available strictly <= t)
            pred_cnt = 0
            for sym, grp_ev in eval30_df.groupby("symbol", sort=False):
                grp_ev = grp_ev.reset_index(drop=True)
                sc_ev = apply_preprocessor(grp_ev[fcols].to_numpy(np.float32), pre_f)
                if len(sc_ev) < 30:
                    continue
                win_ev = np.lib.stride_tricks.sliding_window_view(sc_ev, 30, axis=0)
                m_pred = (grp_ev["date"] >= p_start) & (grp_ev["date"] <= p_end)
                idx_p = np.where(m_pred.to_numpy())[0]
                idx_p = idx_p[idx_p >= 29]
                if len(idx_p) == 0:
                    continue
                seq_p = np.transpose(win_ev[idx_p - 29], (0, 2, 1)).astype(np.float32)
                rp, _, cp = temp_wrapper.predict_batch(seq_p)
                sig = temp_wrapper.compute_directional_and_risk_signals(rp, cp)

                target_dates = grp_ev.loc[idx_p, "date"].to_numpy()
                b_mask = (base["symbol"] == sym) & (base["date"].isin(target_dates))
                b_idx = base.index[b_mask].to_numpy()
                if len(b_idx) != len(idx_p):
                    continue
                if spec_id != "SP-05":
                    ds = sig["directional_score"]
                    base.loc[b_idx, f"{s_pref}_valid"] = True
                    base.loc[b_idx, f"{s_pref}_dir_score"] = ds
                    base.loc[b_idx, f"{s_pref}_confidence"] = sig["confidence"]
                    base.loc[b_idx, f"{s_pref}_expected_return"] = sig["expected_return"]
                    base.loc[b_idx, f"{s_pref}_uncertainty"] = sig["uncertainty"]
                    base.loc[b_idx, f"{s_pref}_proposed_dir"] = np.where(ds > entry_th, 1, np.where(ds < -entry_th, -1, 0)).astype(np.int8)
                    base.loc[b_idx, f"{s_pref}_provenance"] = fold["fold"]
                else:
                    base.loc[b_idx, "sp_05_valid"] = True
                    base.loc[b_idx, "sp_05_downside_risk"] = np.clip(rp[:, 0], 0.0, 0.5)
                    base.loc[b_idx, "sp_05_volatility_forecast"] = np.clip(rp[:, 1], 0.0, 3.0)
                    base.loc[b_idx, "sp_05_tail_loss_prob"] = cp[:, 0]
                    base.loc[b_idx, "sp_05_high_vol_prob"] = cp[:, 1]
                    base.loc[b_idx, "sp_05_uncertainty"] = sig["uncertainty"]
                    base.loc[b_idx, "sp_05_trade_suitability"] = sig["trade_suitability"]
                    base.loc[b_idx, "sp_05_provenance"] = fold["fold"]
                pred_cnt += len(b_idx)
            oof_provenance[spec_id].append({"fold": fold["fold"], "train_end": fold["train_end"], "pred_window": f"{fold['pred_raw_start']}..{fold['pred_end']}", "rows": pred_cnt})
            print(f"  {fold['fold']}: {pred_cnt:,} OOF rows", flush=True)

        # B. Frozen ML V2 checkpoints on strictly unseen post-calibration periods (>= 2024-10-15)
        frozen_cnt = 0
        for sym, grp_ev in eval30_df.groupby("symbol", sort=False):
            grp_ev = grp_ev.reset_index(drop=True)
            sc_ev = apply_preprocessor(grp_ev[fcols].to_numpy(np.float32), frozen_model.preprocessor)
            if len(sc_ev) < 30:
                continue
            win_ev = np.lib.stride_tricks.sliding_window_view(sc_ev, 30, axis=0)
            m_post = grp_ev["date"] >= pd.Timestamp("2024-10-15")
            idx_p = np.where(m_post.to_numpy())[0]
            idx_p = idx_p[idx_p >= 29]
            if len(idx_p) == 0:
                continue
            seq_p = np.transpose(win_ev[idx_p - 29], (0, 2, 1)).astype(np.float32)
            rp, _, cp = frozen_model.predict_batch(seq_p)
            sig = frozen_model.compute_directional_and_risk_signals(rp, cp)

            target_dates = grp_ev.loc[idx_p, "date"].to_numpy()
            b_mask = (base["symbol"] == sym) & (base["date"].isin(target_dates))
            b_idx = base.index[b_mask].to_numpy()
            if len(b_idx) != len(idx_p):
                continue
            if spec_id != "SP-05":
                ds = sig["directional_score"]
                base.loc[b_idx, f"{s_pref}_valid"] = True
                base.loc[b_idx, f"{s_pref}_dir_score"] = ds
                base.loc[b_idx, f"{s_pref}_confidence"] = sig["confidence"]
                base.loc[b_idx, f"{s_pref}_expected_return"] = sig["expected_return"]
                base.loc[b_idx, f"{s_pref}_uncertainty"] = sig["uncertainty"]
                base.loc[b_idx, f"{s_pref}_proposed_dir"] = np.where(ds > entry_th, 1, np.where(ds < -entry_th, -1, 0)).astype(np.int8)
                base.loc[b_idx, f"{s_pref}_provenance"] = "frozen_v2_checkpoint"
            else:
                base.loc[b_idx, "sp_05_valid"] = True
                base.loc[b_idx, "sp_05_downside_risk"] = np.clip(rp[:, 0], 0.0, 0.5)
                base.loc[b_idx, "sp_05_volatility_forecast"] = np.clip(rp[:, 1], 0.0, 3.0)
                base.loc[b_idx, "sp_05_tail_loss_prob"] = cp[:, 0]
                base.loc[b_idx, "sp_05_high_vol_prob"] = cp[:, 1]
                base.loc[b_idx, "sp_05_uncertainty"] = sig["uncertainty"]
                base.loc[b_idx, "sp_05_trade_suitability"] = sig["trade_suitability"]
                base.loc[b_idx, "sp_05_provenance"] = "frozen_v2_checkpoint"
            frozen_cnt += len(b_idx)
        oof_provenance[spec_id].append({"fold": "frozen_v2_post_cal", "pred_window": "2024-10-15..2026-10-23", "rows": frozen_cnt})
        print(f"  frozen_v2_post_cal: {frozen_cnt:,} rows", flush=True)
        base[cache_cols].to_parquet(cache_pq, index=False)
        cache_js.write_text(json.dumps(oof_provenance[spec_id], indent=2), encoding="utf-8")

    # 1b. Causal Quant expert outputs when authentic quant_layer/ is recovered
    if reg_status["quant_ready"]:
        q_cache_pq = META_DATA_DIR / "_oof_cache_qp_all.parquet"
        q_cols = []
        for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
            q = qid.lower().replace("-", "_")
            q_cols += [f"{q}_valid", f"{q}_dir_score", f"{q}_confidence", f"{q}_expected_return", f"{q}_uncertainty", f"{q}_proposed_dir", f"{q}_provenance"]
        if q_cache_pq.exists():
            cached_q = pd.read_parquet(q_cache_pq)
            if len(cached_q) == len(base) and all(c in cached_q.columns for c in q_cols):
                for c in q_cols:
                    base[c] = cached_q[c].to_numpy()
                print("\nLoaded cached authentic causal Quant predictions for QP-01..QP-04.", flush=True)
            else:
                q_cache_pq.unlink(missing_ok=True)
        if not q_cache_pq.exists():
            n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
            print(f"\nGenerating causal Quant predictions for QP-01..QP-04 across eval_30 (workers={n_workers})...", flush=True)
            tasks = []
            sym_indices = {}
            for sym, grp_ev in eval30_df.groupby("symbol", sort=False):
                b_mask = base["symbol"] == sym
                b_idx = base.index[b_mask].to_numpy()
                sym_indices[sym] = b_idx
                tasks.append((sym, grp_ev.copy(), base.loc[b_idx, "date"].tolist()))
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for done_i, (sym, cols_dict) in enumerate(pool.map(_compute_quant_symbol_signals, tasks), 1):
                    b_idx = sym_indices[sym]
                    for col_name, vals in cols_dict.items():
                        base.loc[b_idx, col_name] = vals
                    if done_i % 5 == 0 or done_i == len(tasks):
                        print(f"  Quant symbols processed: {done_i}/{len(tasks)}", flush=True)
            base[q_cols].to_parquet(q_cache_pq, index=False)
    else:
        for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
            q_pref = qid.lower().replace("-", "_")
            base[f"{q_pref}_provenance"] = "missing_quant_layer"

    # 2. Assign Meta-RL chronological splits (embargoes respected)
    base["meta_split"] = "excluded_embargo"
    for sp_name, (d1, d2) in META_SPLITS.items():
        m = (base["date"] >= pd.Timestamp(d1)) & (base["date"] <= pd.Timestamp(d2))
        base.loc[m, "meta_split"] = sp_name

    # 3. Causal rolling trailing specialist performance (lagged by 2 days so t+1/t+2 return never leaks into t)
    trail_ids = ("QP-01", "QP-02", "QP-03", "QP-04", "SP-01", "SP-02", "SP-03", "SP-04")
    for sid in trail_ids:
        s = sid.lower().replace("-", "_")
        pos_w = np.where(base[f"{s}_proposed_dir"] > 0, 1.0, 0.0)
        cf_1d = pos_w * base["exec_ret_1d"].fillna(0.0)
        base[f"cf_ret_1d_{s}"] = cf_1d.astype(np.float32)  # RESEARCH/BASELINE LABEL ONLY, NEVER IN OBS!
        base[f"causal_trail_ret_20_{s}"] = (
            base.groupby("symbol", sort=False)
            .apply(
                lambda g: compute_causal_trail_ret_20_series(g[f"{s}_proposed_dir"], g["exec_ret_1d"]),
                include_groups=False,
            )
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )

    # Clean non-executable tail rows per symbol
    out_path = META_DATA_DIR / "hybrid_experience_eval30.parquet"
    base.to_parquet(out_path, index=False)

    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(out_path.relative_to(ROOT)),
        "sha256": h,
        "rows": int(len(base)),
        "symbols": int(base["symbol"].nunique()),
        "quant_experts_status": (
            "FULL_HYBRID_AUTHENTIC (QP-01..QP-04 authentic quant_layer causal)"
            if reg_status["quant_ready"]
            else "UNAVAILABLE (quant_layer empty; QP-01..QP-04 valid=False)"
        ),
        "ml_v2_hashes": {k: v["model_sha256"] for k, v in reg_status["directional"].items() if k.startswith("SP-")},
        "sp05_hash": reg_status["risk"]["model_sha256"],
        "meta_splits": META_SPLITS,
        "split_counts": base["meta_split"].value_counts().to_dict(),
        "oof_provenance": oof_provenance,
        "build_seconds": round(time.time() - t0, 2),
    }
    (META_ART_DIR / "datasets" / "experience_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved hybrid_experience_eval30.parquet:", json.dumps(manifest["split_counts"], indent=2), flush=True)
    return out_path


if __name__ == "__main__":
    generate_hybrid_experience_dataset()

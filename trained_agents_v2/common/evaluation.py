"""Stage 6 (Phase 5.6): Predictive Validation, Calibration, Realistic Backtesting, Regime & Bootstrap Statistics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel_bins = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(y_prob[mask].mean())
            acc = float(y_true[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
            rel_bins.append({"bin_low": round(lo, 2), "bin_high": round(hi, 2), "count": cnt, "mean_pred": round(conf, 4), "empirical_freq": round(acc, 4)})
    return float(ece), rel_bins


def compute_predictive_metrics(
    y_reg_true: np.ndarray,
    y_reg_pred: np.ndarray,
    reg_names: list[str],
    y_clf_true: np.ndarray,
    y_clf_prob: np.ndarray,
    clf_names: list[str],
) -> dict[str, Any]:
    reg_metrics = {}
    for i, name in enumerate(reg_names):
        yt = y_reg_true[:, i].astype(float)
        yp = y_reg_pred[:, i].astype(float)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[mask], yp[mask]
        if len(yt) < 20:
            continue
        p_ic = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
        s_ic = float(spearmanr(yt, yp).statistic) if np.std(yp) > 1e-12 else 0.0
        nz = np.abs(yt) > 1e-6
        dir_acc = float(np.mean(np.sign(yt[nz]) == np.sign(yp[nz]))) if np.any(nz) else 0.5
        reg_metrics[name] = {
            "n": int(len(yt)),
            "mae": round(float(mean_absolute_error(yt, yp)), 5),
            "rmse": round(float(root_mean_squared_error(yt, yp)), 5),
            "pearson_ic": round(p_ic if np.isfinite(p_ic) else 0.0, 4),
            "spearman_ic": round(s_ic if np.isfinite(s_ic) else 0.0, 4),
            "directional_accuracy": round(dir_acc, 4),
        }

    clf_metrics = {}
    for i, name in enumerate(clf_names):
        yt = y_clf_true[:, i].astype(int)
        yp = np.clip(y_clf_prob[:, i].astype(float), 1e-6, 1.0 - 1e-6)
        if len(np.unique(yt)) < 2:
            continue
        ece, rel_bins = expected_calibration_error(yt, yp, n_bins=10)
        yhat = (yp >= 0.50).astype(int)
        clf_metrics[name] = {
            "n": int(len(yt)),
            "pos_rate": round(float(yt.mean()), 4),
            "roc_auc": round(float(roc_auc_score(yt, yp)), 4),
            "pr_auc": round(float(average_precision_score(yt, yp)), 4),
            "brier_score": round(float(brier_score_loss(yt, yp)), 5),
            "log_loss": round(float(log_loss(yt, yp)), 5),
            "ece": round(ece, 5),
            "balanced_accuracy_05": round(float(balanced_accuracy_score(yt, yhat)), 4),
            "macro_f1_05": round(float(f1_score(yt, yhat, average="macro")), 4),
            "reliability_bins": rel_bins,
        }

    return {"regression": reg_metrics, "classification": clf_metrics}


class TemperatureCalibrator:
    """1-parameter logit temperature scaling fit on Validation NLL (preserves multi-cycle base rates)."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "TemperatureCalibrator":
        p = np.clip(np.asarray(probs_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = logit(p)
        y = np.asarray(y_val, dtype=np.float64)

        def nll(t: float) -> float:
            pt = np.clip(expit(z / t), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y * np.log(pt) + (1.0 - y) * np.log(1.0 - pt)))

        res = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
        self.temperature = float(res.x)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.clip(expit(logit(p) / self.temperature), 0.001, 0.999)


def fit_val_calibrators(y_clf_val: np.ndarray, p_clf_val: np.ndarray, clf_names: list[str]) -> dict[str, TemperatureCalibrator]:
    calibrators = {}
    for i, name in enumerate(clf_names):
        cal = TemperatureCalibrator().fit(p_clf_val[:, i], y_clf_val[:, i])
        calibrators[name] = cal
    return calibrators


def apply_calibrators(p_clf: np.ndarray, clf_names: list[str], calibrators: dict[str, Any]) -> np.ndarray:
    out = np.empty_like(p_clf, dtype=np.float32)
    for i, name in enumerate(clf_names):
        out[:, i] = calibrators[name].predict(p_clf[:, i].astype(float)).astype(np.float32)
    return out


def compute_portfolio_stats(daily_ret: pd.Series, daily_turn: pd.Series | None = None, daily_exp: pd.Series | None = None) -> dict[str, Any]:
    r = daily_ret.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 5:
        return {"n_days": n, "net_return": 0.0, "cagr": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "calmar": 0.0}
    eq = np.cumprod(1.0 + r)
    net_ret = float(eq[-1] - 1.0)
    years = max(n / 252.0, 1.0 / 252.0)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0
    sd = float(np.std(r, ddof=1))
    sharpe = float(np.mean(r) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    down = r[r < 0]
    dsd = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 0.0
    sortino = float(np.mean(r) / dsd * np.sqrt(252.0)) if dsd > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    win_days = float(np.mean(r > 0))
    gains = float(r[r > 0].sum())
    losses = float(abs(r[r < 0].sum()))
    pf = float(gains / losses) if losses > 1e-9 else (10.0 if gains > 0 else 1.0)
    out = {
        "n_days": int(n),
        "net_return": round(net_ret, 5),
        "cagr": round(cagr, 5),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 5),
        "calmar": round(calmar, 3),
        "daily_win_rate": round(win_days, 4),
        "profit_factor": round(pf, 3),
    }
    if daily_turn is not None:
        out["avg_daily_turnover"] = round(float(daily_turn.mean()), 5)
    if daily_exp is not None:
        out["avg_exposure"] = round(float(daily_exp.mean()), 4)
    return out


def block_bootstrap_sharpe(daily_ret: pd.Series, n_boot: int = 500, block_size: int = 10, seed: int = 42) -> dict[str, Any]:
    r = daily_ret.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < 20:
        return {"n_days": n, "ci_low": None, "ci_high": None, "p_gt_0": None}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    sharpes = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        idx = np.concatenate([np.arange(s, min(n, s + block_size)) for s in starts])[:n]
        rb = r[idx]
        sd = np.std(rb, ddof=1)
        sharpes[b] = (np.mean(rb) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    return {
        "n_days": int(n),
        "sharpe_ci_95_low": round(float(np.quantile(sharpes, 0.025)), 3),
        "sharpe_ci_95_high": round(float(np.quantile(sharpes, 0.975)), 3),
        "p_sharpe_gt_0": round(float(np.mean(sharpes > 0.0)), 4),
    }


def run_specialist_daily_backtest(
    meta_df: pd.DataFrame,
    scores: np.ndarray,
    mode: str = "long_only",
    entry_threshold: float = 0.0,
    max_pos_weight: float = 0.10,
    max_gross: float = 1.0,
    oneway_cost_bps: float = 15.0,
    short_borrow_bps_annual: float = 50.0,
    min_hold_smoothing: float = 0.5,
) -> tuple[pd.Series, pd.Series, pd.Series, dict[str, Any]]:
    """Run causal daily portfolio backtest on (symbol, date) predictions.

    Execution convention:
      - Signal at date t close determines target weight w_{t, i}.
      - Trade executes at next bar Open (t+1), earning Open[t+2]/Open[t+1] - 1 on day t+1
        (approximated accurately from consecutive adjusted close-to-close shifted 1 bar or exact adj_open next-day return!).
    Uses exact adj_open[t+2]/adj_open[t+1] - 1 aligned to date t via panel shift(-1) -> 100% causal.
    """
    df = meta_df[["symbol", "date", "adj_open", "adj_close", "regime_mkt_dir", "regime_vol"]].copy()
    df["score"] = np.asarray(scores, dtype=float)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    # Next-day executable 1-bar return: enter at t+1 open, MTM to t+2 open
    df["next_open"] = df.groupby("symbol")["adj_open"].shift(-1)
    df["next2_open"] = df.groupby("symbol")["adj_open"].shift(-2)
    df["exec_ret_1d"] = (df["next2_open"] / df["next_open"] - 1.0).clip(-0.30, 0.30)
    df = df.dropna(subset=["exec_ret_1d"]).copy()

    # Pivot to date x symbol matrices for exact daily portfolio accounting
    piv_sc = df.pivot(index="date", columns="symbol", values="score").sort_index()
    piv_rt = df.pivot(index="date", columns="symbol", values="exec_ret_1d").reindex(piv_sc.index).fillna(0.0)
    mkt_reg = df.groupby("date")[["regime_mkt_dir", "regime_vol"]].first().reindex(piv_sc.index)

    sc_mat = piv_sc.to_numpy(dtype=float)
    rt_mat = piv_rt.to_numpy(dtype=float)
    T, S = sc_mat.shape

    w_prev = np.zeros(S, dtype=float)
    cost_rate = oneway_cost_bps / 10000.0
    borrow_daily = (short_borrow_bps_annual / 10000.0) / 252.0

    daily_rets = np.zeros(T, dtype=float)
    daily_turns = np.zeros(T, dtype=float)
    daily_exps = np.zeros(T, dtype=float)
    trade_pnls = []
    n_trades = 0

    for t in range(T):
        s_t = sc_mat[t]
        valid = np.isfinite(s_t)
        w_tgt = np.zeros(S, dtype=float)

        if mode == "long_only_fixed_scale":
            # Fixed equal-weight denominator by number of valid stocks, scaled by s_t in [0, 1] so abstentions hold cash!
            n_val = max(int(valid.sum()), 1)
            pos_mask = valid & (s_t > entry_threshold)
            if np.any(pos_mask):
                raw_w = np.clip(s_t[pos_mask], 0.0, 1.0) * (max_gross / n_val)
                w_tgt[pos_mask] = np.minimum(raw_w, max_pos_weight)
        elif mode == "long_only":
            pos_mask = valid & (s_t > entry_threshold)
            if np.any(pos_mask):
                mag = np.maximum(s_t[pos_mask] - entry_threshold, 0.0)
                if mag.sum() > 1e-12:
                    raw_w = (mag / mag.sum()) * max_gross
                    w_tgt[pos_mask] = np.minimum(raw_w, max_pos_weight)
                    tot = w_tgt.sum()
                    if tot > max_gross:
                        w_tgt *= max_gross / tot
        elif mode == "long_short":
            long_m = valid & (s_t > entry_threshold)
            short_m = valid & (s_t < -entry_threshold)
            if np.any(long_m):
                mag = np.maximum(s_t[long_m] - entry_threshold, 0.0)
                if mag.sum() > 1e-12:
                    w_tgt[long_m] = np.minimum((mag / mag.sum()) * (0.5 * max_gross), max_pos_weight)
            if np.any(short_m):
                mag = np.maximum(-s_t[short_m] - entry_threshold, 0.0)
                if mag.sum() > 1e-12:
                    w_tgt[short_m] = -np.minimum((mag / mag.sum()) * (0.5 * max_gross), max_pos_weight)

        # Smooth rebalancing to avoid excessive daily micro-turnover
        w_new = min_hold_smoothing * w_tgt + (1.0 - min_hold_smoothing) * w_prev
        dw = np.abs(w_new - w_prev)
        turn = float(dw.sum())
        n_trades += int((dw > 0.005).sum())

        gross_ret = float(np.sum(w_new * rt_mat[t]))
        short_exp = float(np.sum(np.abs(np.minimum(w_new, 0.0))))
        net_ret = gross_ret - turn * cost_rate - short_exp * borrow_daily

        daily_rets[t] = net_ret
        daily_turns[t] = turn
        daily_exps[t] = float(np.sum(np.abs(w_new)))
        if abs(net_ret) > 1e-9:
            trade_pnls.append(net_ret)
        w_prev = w_new

    idx = piv_sc.index
    r_ser = pd.Series(daily_rets, index=idx, name="net_ret")
    t_ser = pd.Series(daily_turns, index=idx, name="turnover")
    e_ser = pd.Series(daily_exps, index=idx, name="exposure")

    stats = compute_portfolio_stats(r_ser, t_ser, e_ser)
    stats["rebalance_events"] = int(n_trades)
    stats["bootstrap"] = block_bootstrap_sharpe(r_ser)

    # Regime breakdown
    reg_stats = {}
    for col in ["regime_mkt_dir", "regime_vol"]:
        for val, grp_idx in mkt_reg.groupby(col).groups.items():
            sub_r = r_ser.loc[grp_idx]
            st = compute_portfolio_stats(sub_r, t_ser.loc[grp_idx], e_ser.loc[grp_idx])
            st["adequate_sample"] = len(sub_r) >= 35
            reg_stats[f"{col}:{val}"] = st

    # Composite regime
    comp = mkt_reg["regime_mkt_dir"] + " / " + mkt_reg["regime_vol"] + " vol"
    for val, grp_idx in comp.groupby(comp).groups.items():
        sub_r = r_ser.loc[grp_idx]
        st = compute_portfolio_stats(sub_r, t_ser.loc[grp_idx], e_ser.loc[grp_idx])
        st["adequate_sample"] = len(sub_r) >= 35
        reg_stats[f"composite:{val}"] = st

    stats["by_regime"] = reg_stats
    return r_ser, t_ser, e_ser, stats

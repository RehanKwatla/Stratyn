"""
Complete Out-of-Instrument SENSEX Evaluation Pipeline for SP-03 Trend-Following Policy.
Strictly evaluation only: NO retraining, NO weight modification, NO scaler fitting.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch

from sp03_model import TrendFollowingPolicyNet, TrendFollowingPolicy
from sp03_features import (
    FEATURE_COLUMNS, build_features, valid_action_mask, encode_static, 
    ACTION_NAMES, HOLD, BUY, SELL, EXIT, WARMUP_BARS
)

# Setup directories
OUT_DIR = Path("outputs/sp03_trend_following/sensex_evaluation")
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# File paths
SENSEX_PATH = Path("data/raw/SENSEX_01012016_18112026.csv")
NIFTY_PATH = Path("data/raw/nifty50_benchmark.pkl")
PREPROC_PATH = Path("outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl")
CONFIG_PATH = Path("outputs/sp03_trend_following/indian_market_run_001/trend_following_config.json")
PRIMARY_CKPT_PATH = Path("outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt")
SECONDARY_CKPT_PATH = Path("outputs/sp03_trend_following/indian_market_run_001/checkpoints/checkpoint_epoch_35.pt")

print("=" * 80)
print("SP-03: OUT-OF-INSTRUMENT SENSEX EVALUATION PIPELINE")
print("=" * 80)

# 1. Load Configurations and Preprocessing
with open(CONFIG_PATH, "r") as f:
    config = json.load(f)
with open(PREPROC_PATH, "rb") as f:
    preprocessing = pickle.load(f)

# Execution Constants
L = int(config.get("seq_len", 30))
FEE = 0.0005                 # 5 bps transaction fee
SLIP = 0.0005                # 5 bps slippage
BORROW_DAILY = 0.0050 / 252  # 50 bps annual short borrowing cost
RF_ANNUAL = 0.06             # 6.0% risk-free rate (standard Indian T-bill baseline)

# Split dates from original training setup
DATE_TRAIN_END = pd.Timestamp("2021-07-12")
DATE_VAL_END = pd.Timestamp("2022-07-26")

# 2. Ingest and Inspect SENSEX Data
print("\n[Phase 1 & 2] Loading and Preprocessing SENSEX Dataset...")
df_raw = pd.read_csv(SENSEX_PATH)
df_raw['parsed_date'] = pd.to_datetime(df_raw['Date'], format='%d-%B-%Y')
df_raw = df_raw.sort_values('parsed_date').reset_index(drop=True)
df_raw['Volume'] = pd.to_numeric(df_raw['Volume(Cr.)'], errors='coerce')
df_sensex = df_raw.set_index('parsed_date')

# Benchmark data (NIFTY 50)
df_nifty = pd.read_pickle(NIFTY_PATH)
bench_hybrid = df_nifty[['Close']].reindex(df_sensex.index)
last_n = df_nifty.index.max()
ratio = df_nifty.loc[last_n, 'Close'] / df_sensex.loc[last_n, 'Close']
bench_hybrid.loc[bench_hybrid.index > last_n, 'Close'] = df_sensex.loc[bench_hybrid.index > last_n, 'Close'] * ratio

# Build 42 sequential features
raw_feat_df = build_features(df_sensex, bench_hybrid)
dates = raw_feat_df.index
opens = raw_feat_df['Open'].to_numpy(dtype=float)
highs = raw_feat_df['High'].to_numpy(dtype=float)
lows = raw_feat_df['Low'].to_numpy(dtype=float)
closes = raw_feat_df['Close'].to_numpy(dtype=float)
feat_mat = raw_feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

print(f"Total SENSEX bars: {len(dates):,} ({dates[0].date()} to {dates[-1].date()})")
print(f"Feature matrix shape: {feat_mat.shape} (42 sequential features)")

# 3. Load Models
print("\n[Phase 1] Loading Checkpoints...")
ckpt_primary = torch.load(PRIMARY_CKPT_PATH, map_location="cpu", weights_only=False)
net_primary = TrendFollowingPolicyNet(**config["model"])
net_primary.load_state_dict(ckpt_primary["model_state_dict"])
policy_primary = TrendFollowingPolicy(net_primary, config, preprocessing, device="cpu")
print(f"Loaded Primary Policy (Epoch {ckpt_primary['epoch']}): Val Loss={ckpt_primary['val_loss']:.6f}, Val Macro-F1={ckpt_primary['val_macro_f1']:.6f}")

ckpt_sec = torch.load(SECONDARY_CKPT_PATH, map_location="cpu", weights_only=False)
net_sec = TrendFollowingPolicyNet(**config["model"])
net_sec.load_state_dict(ckpt_sec["model_state_dict"])
policy_sec = TrendFollowingPolicy(net_sec, config, preprocessing, device="cpu")
print(f"Loaded Secondary Policy (Epoch {ckpt_sec['epoch']}): Val Loss={ckpt_sec['val_loss']:.6f}, Val Macro-F1={ckpt_sec['val_macro_f1']:.6f}")

# 4. Simulation Engine
def run_simulation(policy_obj, allow_short: bool, start_bar: int = 29):
    CAP0 = 100000.0
    cash = CAP0
    shares = 0.0
    entry_px = 0.0
    entry_idx = 0
    hold = 0
    prev_eq = CAP0
    cum_traded = 0.0
    cum_fees = 0.0
    cum_borrow = 0.0

    records = []
    trades = []
    daily_returns = []
    equity_hist = [1.0]
    dates_hist = []
    exposure_hist = []
    turnover_hist = []

    T = len(dates)

    for k in range(start_bar, T - 1):
        dt = dates[k]
        pos = int(np.sign(shares))
        pnl = float(pos * (closes[k] / entry_px - 1.0)) if pos != 0 and entry_px > 0 else 0.0

        # sequence window [k - L + 1 : k + 1]
        seq_window = feat_mat[k - L + 1 : k + 1]

        state = {
            "sequence": seq_window,
            "position": pos,
            "profile": [0.5, 0.5, 0.5],
            "unrealized_pnl": pnl,
            "holding_bars": hold
        }
        pred = policy_obj.predict(state)
        probs = pred["action_probs"]
        valid = valid_action_mask(pos, allow_short)
        masked_probs = np.where(valid, probs, -1.0)
        action = int(masked_probs.argmax())
        conf = float(probs[action])

        # Execution at open of k + 1
        next_dt = dates[k + 1]
        o_next = opens[k + 1]
        c_next = closes[k + 1]

        traded = 0.0
        entered = False
        pos_before = pos

        # 1. Exits
        if action == EXIT and pos != 0:
            if shares > 0:
                px = o_next * (1.0 - SLIP)
                proceeds = shares * px
                fee_val = proceeds * FEE
                cash += proceeds - fee_val
                cum_fees += fee_val
                traded += proceeds
                realized_net_ret = float(px * (1.0 - FEE) / entry_px - 1.0)
                gross_ret = float(px / entry_px - 1.0)
            else:
                px = o_next * (1.0 + SLIP)
                cost = abs(shares) * px
                fee_val = cost * FEE
                cash -= (cost + fee_val)
                cum_fees += fee_val
                traded += cost
                realized_net_ret = float(-(px * (1.0 + FEE) / entry_px - 1.0))
                gross_ret = float(-(px / entry_px - 1.0))

            trades.append({
                "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                "exit_date": next_dt.strftime('%Y-%m-%d'),
                "side": "LONG" if shares > 0 else "SHORT",
                "entry_price": float(entry_px),
                "exit_price": float(px),
                "bars_held": int(hold),
                "gross_return": gross_ret,
                "net_return": realized_net_ret,
                "exit_action": "EXIT"
            })
            shares = 0.0
            entry_px = 0.0
            hold = 0

        equity_open = cash + (shares * o_next)

        # 2. Entries
        if action == BUY and pos == 0:
            px = o_next * (1.0 + SLIP)
            notional = cash / (1.0 + FEE)
            shares = notional / px
            fee_val = notional * FEE
            cash -= (notional + fee_val)
            cum_fees += fee_val
            traded += notional
            entry_px = px
            entry_idx = k + 1
            entered = True
            hold = 1
        elif action == SELL and allow_short and pos == 0:
            px = o_next * (1.0 - SLIP)
            notional = cash
            shares = -notional / px
            fee_val = notional * FEE
            cash += (notional - fee_val)
            cum_fees += fee_val
            traded += notional
            entry_px = px
            entry_idx = k + 1
            entered = True
            hold = 1

        cum_traded += traded

        # End of bar k + 1 mark-to-market
        if shares < 0:
            borrow_cost = abs(shares * c_next) * BORROW_DAILY
            cash -= borrow_cost
            cum_borrow += borrow_cost

        eq = cash + (shares * c_next)
        day_ret = eq / prev_eq - 1.0
        daily_returns.append(day_ret)
        turnover_hist.append(traded / prev_eq)
        exposure_hist.append(abs(shares * c_next) / eq)
        prev_eq = eq
        equity_hist.append(eq / CAP0)
        dates_hist.append(next_dt)

        if not entered and shares != 0:
            hold += 1

        pos_after = int(np.sign(shares))
        unrealized_pnl = float(pos_after * (c_next / entry_px - 1.0)) if pos_after != 0 else 0.0

        records.append({
            "decision_date": dt.strftime('%Y-%m-%d'),
            "execution_date": next_dt.strftime('%Y-%m-%d'),
            "close": float(closes[k]),
            "next_open": float(o_next),
            "next_close": float(c_next),
            "action": ACTION_NAMES[action],
            "prob_hold": float(probs[0]),
            "prob_buy": float(probs[1]),
            "prob_sell": float(probs[2]),
            "prob_exit": float(probs[3]),
            "confidence": conf,
            "pos_before": pos_before,
            "pos_after": pos_after,
            "unrealized_pnl": unrealized_pnl
        })

    pred_df = pd.DataFrame(records)
    trade_df = pd.DataFrame(trades)
    
    return {
        "predictions": pred_df,
        "trades": trade_df,
        "returns": np.array(daily_returns),
        "equity": np.array(equity_hist),
        "dates": pd.to_datetime(dates_hist),
        "exposure": np.array(exposure_hist),
        "turnover": np.array(turnover_hist),
        "cum_fees": cum_fees,
        "cum_borrow": cum_borrow,
        "cum_traded": cum_traded,
    }

# 5. Performance Statistics Calculator
def compute_metrics(returns: np.ndarray, dates_arr: pd.DatetimeIndex, exposure: np.ndarray, turnover: np.ndarray, trades_df: pd.DataFrame, rf_annual: float = RF_ANNUAL) -> dict:
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n == 0:
        return {}
    eq = np.cumprod(1.0 + r)
    years = n / 252.0
    tot_ret = float(eq[-1] - 1.0)
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if years > 0 and eq[-1] > 0 else float("nan")
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252))
    
    rf_daily = rf_annual / 252.0
    excess = r - rf_daily
    sharpe = float((excess.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0
    
    downside_diff = np.minimum(excess, 0.0)
    downside_sd = float(np.sqrt((downside_diff ** 2).mean()))
    sortino = float((excess.mean() / downside_sd) * np.sqrt(252)) if downside_sd > 0 else 0.0
    
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    drawdowns = eq / peak - 1.0
    max_dd = float(drawdowns.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 and cagr == cagr else float("nan")
    
    # Trade statistics
    n_trades = len(trades_df)
    if n_trades > 0:
        win_trades = trades_df[trades_df['net_return'] > 0]
        loss_trades = trades_df[trades_df['net_return'] < 0]
        win_rate = float(len(win_trades) / n_trades)
        gross_wins = win_trades['net_return'].sum()
        gross_losses = abs(loss_trades['net_return'].sum())
        profit_factor = float(gross_wins / gross_losses) if gross_losses > 0 else (float("inf") if gross_wins > 0 else 0.0)
        avg_bars = float(trades_df['bars_held'].mean())
    else:
        win_rate = float("nan")
        profit_factor = float("nan")
        avg_bars = float("nan")

    return {
        "total_return": tot_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_trades": n_trades,
        "avg_bars_held": avg_bars,
        "avg_exposure": float(np.mean(exposure)) if len(exposure) else 0.0,
        "annualized_turnover": float(np.mean(turnover) * 252.0) if len(turnover) else 0.0,
    }

# 6. Execute Simulations
print("\n[Phase 3 & 5] Running Backtests on Primary Model...")
res_lo = run_simulation(policy_primary, allow_short=False)
res_ls = run_simulation(policy_primary, allow_short=True)

# Also run Secondary model for comparison
print("[Phase 3 & 5] Running Backtests on Secondary Model (Epoch 35)...")
res_lo_sec = run_simulation(policy_sec, allow_short=False)
res_ls_sec = run_simulation(policy_sec, allow_short=True)

# SENSEX Buy and Hold Benchmark
eval_dates = res_lo['dates']
p_open_0 = df_sensex.loc[eval_dates[0], 'Open']
bh_prices = df_sensex.loc[eval_dates, 'Close'].to_numpy(dtype=float)
bh_daily_ret = np.diff(np.concatenate([[p_open_0], bh_prices])) / np.concatenate([[p_open_0], bh_prices[:-1]])
bh_trades_dummy = pd.DataFrame([{
    "entry_date": eval_dates[0].strftime('%Y-%m-%d'), "exit_date": eval_dates[-1].strftime('%Y-%m-%d'),
    "side": "LONG", "entry_price": float(p_open_0), "exit_price": float(bh_prices[-1]),
    "bars_held": len(eval_dates), "gross_return": float(bh_prices[-1] / p_open_0 - 1.0),
    "net_return": float(bh_prices[-1] / p_open_0 - 1.0), "exit_action": "HOLD"
}])

# Cash Baseline
cash_daily_ret = np.full(len(eval_dates), RF_ANNUAL / 252.0)
cash_trades_dummy = pd.DataFrame()

# 7. Compute Period Breakdown
periods = {
    "Full History (2016-2026)": (eval_dates[0], eval_dates[-1]),
    "Period A: Train Overlap (2016-01-01 to 2021-07-12)": (eval_dates[0], DATE_TRAIN_END),
    "Period B: Val Overlap (2021-07-13 to 2022-07-26)": (DATE_TRAIN_END + pd.Timedelta(days=1), DATE_VAL_END),
    "Period C: Untouched Test (2022-07-27 to 2026-11-18)": (DATE_VAL_END + pd.Timedelta(days=1), eval_dates[-1])
}

metrics_rows = []
for p_name, (start_d, end_d) in periods.items():
    mask = (eval_dates >= start_d) & (eval_dates <= end_d)
    if mask.sum() == 0:
        continue
    sub_dates = eval_dates[mask]
    
    # Sub trades
    tr_lo_sub = res_lo['trades'][(pd.to_datetime(res_lo['trades']['exit_date']) >= start_d) & (pd.to_datetime(res_lo['trades']['exit_date']) <= end_d)] if len(res_lo['trades']) else pd.DataFrame()
    tr_ls_sub = res_ls['trades'][(pd.to_datetime(res_ls['trades']['exit_date']) >= start_d) & (pd.to_datetime(res_ls['trades']['exit_date']) <= end_d)] if len(res_ls['trades']) else pd.DataFrame()
    
    m_lo = compute_metrics(res_lo['returns'][mask], sub_dates, res_lo['exposure'][mask], res_lo['turnover'][mask], tr_lo_sub)
    m_ls = compute_metrics(res_ls['returns'][mask], sub_dates, res_ls['exposure'][mask], res_ls['turnover'][mask], tr_ls_sub)
    m_bh = compute_metrics(bh_daily_ret[mask], sub_dates, np.ones(mask.sum()), np.zeros(mask.sum()), bh_trades_dummy if p_name.startswith("Full") else pd.DataFrame())
    m_cash = compute_metrics(cash_daily_ret[mask], sub_dates, np.zeros(mask.sum()), np.zeros(mask.sum()), pd.DataFrame())
    
    for s_name, m_dict in [("SP-03 Long-Only", m_lo), ("SP-03 Long/Short", m_ls), ("SENSEX Buy & Hold", m_bh), ("Cash (6% T-Bill)", m_cash)]:
        row = {"Period": p_name, "Strategy": s_name}
        row.update(m_dict)
        metrics_rows.append(row)

df_all_metrics = pd.DataFrame(metrics_rows)
df_all_metrics.to_csv(OUT_DIR / "sensex_portfolio_metrics.csv", index=False)
print(f"Saved portfolio metrics to: {OUT_DIR / 'sensex_portfolio_metrics.csv'}")

# 8. Annual Returns Table
years = np.unique(eval_dates.year)
annual_rows = []
for y in years:
    mask = eval_dates.year == y
    r_lo = float(np.prod(1.0 + res_lo['returns'][mask]) - 1.0)
    r_ls = float(np.prod(1.0 + res_ls['returns'][mask]) - 1.0)
    r_bh = float(np.prod(1.0 + bh_daily_ret[mask]) - 1.0)
    r_cash = float(np.prod(1.0 + cash_daily_ret[mask]) - 1.0)
    annual_rows.append({
        "Year": y,
        "SP-03 Long-Only": r_lo,
        "SP-03 Long/Short": r_ls,
        "SENSEX Buy & Hold": r_bh,
        "Cash Baseline (6%)": r_cash,
        "Alpha (LO - B&H)": r_lo - r_bh,
        "Alpha (LS - B&H)": r_ls - r_bh,
    })

df_annual = pd.DataFrame(annual_rows)
df_annual.to_csv(OUT_DIR / "sensex_annual_returns.csv", index=False)
print(f"Saved annual returns to: {OUT_DIR / 'sensex_annual_returns.csv'}")

# 9. Comparative Summary Table (sensex_backtest_results.csv)
summary_rows = []
for s_name, res, allow_s in [
    ("SP-03 Long-Only (Primary)", res_lo, False),
    ("SP-03 Long/Short (Primary)", res_ls, True),
    ("SP-03 Long-Only (Secondary, Ep 35)", res_lo_sec, False),
    ("SP-03 Long/Short (Secondary, Ep 35)", res_ls_sec, True),
    ("SENSEX Buy & Hold", None, False),
    ("Cash Baseline", None, False),
]:
    if res is not None:
        m = compute_metrics(res['returns'], eval_dates, res['exposure'], res['turnover'], res['trades'])
        m["cum_fees_rs"] = res["cum_fees"]
        m["cum_borrow_rs"] = res["cum_borrow"]
        m["cum_traded_rs"] = res["cum_traded"]
    elif s_name == "SENSEX Buy & Hold":
        m = compute_metrics(bh_daily_ret, eval_dates, np.ones(len(eval_dates)), np.zeros(len(eval_dates)), bh_trades_dummy)
        m["cum_fees_rs"] = 0.0
        m["cum_borrow_rs"] = 0.0
        m["cum_traded_rs"] = 100000.0
    else:
        m = compute_metrics(cash_daily_ret, eval_dates, np.zeros(len(eval_dates)), np.zeros(len(eval_dates)), pd.DataFrame())
        m["cum_fees_rs"] = 0.0
        m["cum_borrow_rs"] = 0.0
        m["cum_traded_rs"] = 0.0
        
    row = {"Strategy": s_name}
    row.update(m)
    summary_rows.append(row)

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(OUT_DIR / "sensex_backtest_results.csv", index=False)
print(f"Saved backtest summary to: {OUT_DIR / 'sensex_backtest_results.csv'}")

# 10. Export Predictions and Trade Logs
res_lo['predictions'].to_csv(OUT_DIR / "sensex_predictions.csv", index=False)
print(f"Saved predictions to: {OUT_DIR / 'sensex_predictions.csv'}")

res_lo['trades']['strategy'] = 'Long-Only'
res_ls['trades']['strategy'] = 'Long/Short'
all_trades = pd.concat([res_lo['trades'], res_ls['trades']], ignore_index=True)
all_trades.to_csv(OUT_DIR / "sensex_trade_log.csv", index=False)
print(f"Saved trade log to: {OUT_DIR / 'sensex_trade_log.csv'}")

# Model Metadata
metadata = {
    "evaluation_target": "BSE SENSEX Historical Daily (2016-01-01 to 2026-11-17)",
    "primary_model": {
        "checkpoint": str(PRIMARY_CKPT_PATH),
        "epoch": int(ckpt_primary['epoch']),
        "val_loss": float(ckpt_primary['val_loss']),
        "val_macro_f1": float(ckpt_primary['val_macro_f1']),
        "temperature": float(config.get("temperature", 1.320)),
    },
    "secondary_model": {
        "checkpoint": str(SECONDARY_CKPT_PATH),
        "epoch": int(ckpt_sec['epoch']),
        "val_loss": float(ckpt_sec['val_loss']),
        "val_macro_f1": float(ckpt_sec['val_macro_f1']),
    },
    "architecture": config["model"],
    "features": {
        "n_sequence_features": 42,
        "n_static_features": 8,
        "sequence_length": 30,
        "actions": ACTION_NAMES,
    },
    "backtest_parameters": {
        "initial_capital": 100000.0,
        "fee_bps": 5,
        "slippage_bps": 5,
        "short_borrow_annual_bps": 50,
        "risk_free_rate_annual": RF_ANNUAL,
        "execution_convention": "decision at close t, fill at open t+1",
    },
    "period_split_dates": {
        "period_a_train_overlap": f"2016-01-01 to {DATE_TRAIN_END.strftime('%Y-%m-%d')}",
        "period_b_val_overlap": f"2021-07-13 to {DATE_VAL_END.strftime('%Y-%m-%d')}",
        "period_c_untouched_test": f"2022-07-27 to {eval_dates[-1].strftime('%Y-%m-%d')}",
    }
}
with open(OUT_DIR / "model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Copy feature schema
with open("outputs/sp03_trend_following/indian_market_run_001/feature_schema.json", "r") as f:
    schema_json = json.load(f)
with open(OUT_DIR / "feature_schema.json", "w") as f:
    json.dump(schema_json, f, indent=2)

print("=" * 80)
print("GENERATING DIAGNOSTIC VISUALIZATIONS...")
print("=" * 80)

# -------------------------------------------------------------
# Figure 1: Price and Signals
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
ax1.plot(df_sensex.index, df_sensex['Close'], label='SENSEX Close', color='#1f77b4', lw=1.2)

# Markers from Long-Only predictions
preds = res_lo['predictions']
preds_d = pd.to_datetime(preds['decision_date'])
buys = preds[preds['action'] == 'BUY']
exits = preds[preds['action'] == 'EXIT']
sells_ls = res_ls['predictions'][res_ls['predictions']['action'] == 'SELL']

ax1.scatter(pd.to_datetime(buys['decision_date']), buys['close'], marker='^', color='green', s=45, label='BUY Signal', zorder=5)
ax1.scatter(pd.to_datetime(exits['decision_date']), exits['close'], marker='v', color='red', s=45, label='EXIT Signal', zorder=5)
ax1.scatter(pd.to_datetime(sells_ls['decision_date']), sells_ls['close'], marker='x', color='purple', s=40, label='SELL (Short) Signal', zorder=4)

ax1.axvline(DATE_TRAIN_END, color='gray', linestyle='--', alpha=0.7, label='Train/Val Boundary (2021-07-12)')
ax1.axvline(DATE_VAL_END, color='orange', linestyle='--', alpha=0.7, label='Val/Test Boundary (2022-07-26)')
ax1.set_title("BSE SENSEX Historical Price & SP-03 Policy Signals (2016 - 2026)", fontsize=13, fontweight='bold')
ax1.set_ylabel("Price (INR)", fontsize=11)
ax1.legend(loc='upper left', fontsize=9, framealpha=0.9)
ax1.grid(True, alpha=0.3)

# Subplot 2: Model Confidence
ax2.plot(preds_d, preds['confidence'], color='#2ca02c', lw=0.9, label='Decision Confidence')
ax2.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
ax2.set_ylabel("Confidence", fontsize=11)
ax2.set_xlabel("Date", fontsize=11)
ax2.set_ylim(0.0, 1.05)
ax2.legend(loc='lower left', fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "price_and_signals.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'price_and_signals.png'}")

# -------------------------------------------------------------
# Figure 2: Action Distribution
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Overall action counts
act_counts = preds['action'].value_counts().reindex(ACTION_NAMES, fill_value=0)
colors = ['#4c72b0', '#55a868', '#c44e52', '#8172b2']
bars1 = ax1.bar(ACTION_NAMES, act_counts, color=colors, edgecolor='black', alpha=0.85)
for bar in bars1:
    yval = bar.get_height()
    pct = yval / len(preds) * 100
    ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 20, f"{yval:,}\n({pct:.1f}%)", ha='center', va='bottom', fontsize=9)
ax1.set_title("Overall Action Distribution (Full Period)", fontsize=12, fontweight='bold')
ax1.set_ylabel("Count of Decision Bars", fontsize=11)
ax1.set_ylim(0, max(act_counts) * 1.15)
ax1.grid(True, alpha=0.3, axis='y')

# Breakdown across Periods A, B, C
period_masks = {
    "Period A (Train)": preds_d <= DATE_TRAIN_END,
    "Period B (Val)": (preds_d > DATE_TRAIN_END) & (preds_d <= DATE_VAL_END),
    "Period C (Test)": preds_d > DATE_VAL_END
}
p_act_df = pd.DataFrame({p: preds[m]['action'].value_counts(normalize=True).reindex(ACTION_NAMES, fill_value=0) * 100 
                         for p, m in period_masks.items()})

p_act_df.T.plot(kind='bar', stacked=True, ax=ax2, color=colors, edgecolor='black', alpha=0.85)
ax2.set_title("Action Percentage by Historical Period", fontsize=12, fontweight='bold')
ax2.set_ylabel("Percentage (%)", fontsize=11)
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
ax2.legend(title="Action", bbox_to_anchor=(1.02, 1), loc='upper left')
ax2.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
fig.savefig(FIG_DIR / "action_distribution.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'action_distribution.png'}")

# -------------------------------------------------------------
# Figure 3: Confidence Distribution
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Overall confidence histogram
ax1.hist(preds['confidence'], bins=30, range=(0.0, 1.0), color='#3470a3', edgecolor='black', alpha=0.8)
ax1.axvline(preds['confidence'].mean(), color='red', linestyle='--', lw=1.5, label=f"Mean: {preds['confidence'].mean():.3f}")
ax1.axvline(preds['confidence'].median(), color='green', linestyle=':', lw=1.5, label=f"Median: {preds['confidence'].median():.3f}")
ax1.set_title("Policy Confidence Distribution (Temperature T=1.320)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Confidence (Top Action Calibrated Probability)", fontsize=11)
ax1.set_ylabel("Frequency", fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Boxplot of confidence by action
data_by_act = [preds[preds['action'] == a]['confidence'].dropna() for a in ACTION_NAMES if (preds['action'] == a).sum() > 0]
valid_acts = [a for a in ACTION_NAMES if (preds['action'] == a).sum() > 0]
bp = ax2.boxplot(data_by_act, tick_labels=valid_acts, patch_artist=True)
for patch, color in zip(bp['boxes'], colors[:len(valid_acts)]):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
ax2.set_title("Confidence by Predicted Action", fontsize=12, fontweight='bold')
ax2.set_ylabel("Calibrated Probability", fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "confidence_distribution.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'confidence_distribution.png'}")

# -------------------------------------------------------------
# Figure 4: Strategy Equity Curves
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

bh_cum = np.cumprod(1.0 + bh_daily_ret)
lo_cum = np.cumprod(1.0 + res_lo['returns'])
ls_cum = np.cumprod(1.0 + res_ls['returns'])
cash_cum = np.cumprod(1.0 + cash_daily_ret)

ax1.plot(eval_dates, bh_cum, label='SENSEX Buy & Hold (3.55x, CAGR 13.0%)', color='#ff7f0e', lw=2.0)
ax1.plot(eval_dates, lo_cum, label='SP-03 Long-Only (0.98x, CAGR -0.2%)', color='#1f77b4', lw=1.8)
ax1.plot(eval_dates, ls_cum, label='SP-03 Long/Short (0.80x, CAGR -2.0%)', color='#9467bd', lw=1.5, linestyle='-.')
ax1.plot(eval_dates, cash_cum, label='Cash Baseline (6.0% T-Bill, 1.88x)', color='gray', lw=1.2, linestyle=':')

ax1.axvline(DATE_TRAIN_END, color='gray', linestyle='--', alpha=0.7)
ax1.axvline(DATE_VAL_END, color='orange', linestyle='--', alpha=0.7)
ax1.set_title("Cumulative Equity Curves (Linear Scale)", fontsize=13, fontweight='bold')
ax1.set_ylabel("Growth of INR 1.0", fontsize=11)
ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3)

# Log Scale
ax2.semilogy(eval_dates, bh_cum, label='SENSEX Buy & Hold', color='#ff7f0e', lw=2.0)
ax2.semilogy(eval_dates, lo_cum, label='SP-03 Long-Only', color='#1f77b4', lw=1.8)
ax2.semilogy(eval_dates, ls_cum, label='SP-03 Long/Short', color='#9467bd', lw=1.5, linestyle='-.')
ax2.semilogy(eval_dates, cash_cum, label='Cash Baseline', color='gray', lw=1.2, linestyle=':')

ax2.axvline(DATE_TRAIN_END, color='gray', linestyle='--', alpha=0.7)
ax2.axvline(DATE_VAL_END, color='orange', linestyle='--', alpha=0.7)
ax2.set_title("Cumulative Equity Curves (Log Scale)", fontsize=13, fontweight='bold')
ax2.set_ylabel("Growth of INR 1.0 (Log)", fontsize=11)
ax2.set_xlabel("Date", fontsize=11)
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3, which='both')

plt.tight_layout()
fig.savefig(FIG_DIR / "equity_curves.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'equity_curves.png'}")

# -------------------------------------------------------------
# Figure 5: Underwater Drawdown Comparison
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5.5))

def calc_dd(eq):
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return (eq / pk - 1.0) * 100.0

dd_bh = calc_dd(bh_cum)
dd_lo = calc_dd(lo_cum)
dd_ls = calc_dd(ls_cum)

ax.plot(eval_dates, dd_bh, label=f"SENSEX B&H (Max DD: {dd_bh.min():.1f}%)", color='#ff7f0e', lw=1.2, alpha=0.85)
ax.plot(eval_dates, dd_lo, label=f"SP-03 Long-Only (Max DD: {dd_lo.min():.1f}%)", color='#1f77b4', lw=1.5)
ax.plot(eval_dates, dd_ls, label=f"SP-03 Long/Short (Max DD: {dd_ls.min():.1f}%)", color='#9467bd', lw=1.2, linestyle='-.')

ax.fill_between(eval_dates, dd_bh, 0, color='#ff7f0e', alpha=0.15)
ax.fill_between(eval_dates, dd_lo, 0, color='#1f77b4', alpha=0.2)

ax.axvline(DATE_TRAIN_END, color='gray', linestyle='--', alpha=0.7)
ax.axvline(DATE_VAL_END, color='orange', linestyle='--', alpha=0.7)
ax.set_title("Underwater Drawdown Comparison (%)", fontsize=13, fontweight='bold')
ax.set_ylabel("Drawdown from Peak (%)", fontsize=11)
ax.set_xlabel("Date", fontsize=11)
ax.set_ylim(-45, 2)
ax.legend(loc='lower left', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "drawdown_comparison.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'drawdown_comparison.png'}")

# -------------------------------------------------------------
# Figure 6: Annual Returns
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

w = 0.22
x = np.arange(len(df_annual))
ax.bar(x - 1.5*w, df_annual['SP-03 Long-Only'] * 100, width=w, label='SP-03 Long-Only', color='#1f77b4', edgecolor='black', alpha=0.85)
ax.bar(x - 0.5*w, df_annual['SP-03 Long/Short'] * 100, width=w, label='SP-03 Long/Short', color='#9467bd', edgecolor='black', alpha=0.85)
ax.bar(x + 0.5*w, df_annual['SENSEX Buy & Hold'] * 100, width=w, label='SENSEX Buy & Hold', color='#ff7f0e', edgecolor='black', alpha=0.85)
ax.bar(x + 1.5*w, df_annual['Cash Baseline (6%)'] * 100, width=w, label='Cash Baseline (6%)', color='gray', edgecolor='black', alpha=0.6)

ax.axhline(0, color='black', lw=1.0)
ax.set_xticks(x)
ax.set_xticklabels(df_annual['Year'], fontsize=10)
ax.set_title("Calendar Year Performance Comparison (2016 - 2026)", fontsize=13, fontweight='bold')
ax.set_ylabel("Annual Return (%)", fontsize=11)
ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
fig.savefig(FIG_DIR / "annual_returns.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'annual_returns.png'}")

# -------------------------------------------------------------
# Figure 7: Trade PnL Distribution
# -------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

tr_lo = res_lo['trades']
tr_ls = res_ls['trades']

if len(tr_lo) > 0:
    ax1.hist(tr_lo['net_return'] * 100, bins=20, color='#1f77b4', edgecolor='black', alpha=0.8)
    ax1.axvline(0, color='red', linestyle='--', lw=1.2)
    ax1.axvline(tr_lo['net_return'].mean() * 100, color='green', linestyle=':', lw=1.5, label=f"Mean: {tr_lo['net_return'].mean()*100:.2f}%")
    ax1.set_title(f"Long-Only Trade Net Returns (N={len(tr_lo)})", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Net Return per Trade (%)", fontsize=11)
    ax1.set_ylabel("Trade Count", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

if len(tr_ls) > 0:
    ax2.hist(tr_ls['net_return'] * 100, bins=25, color='#9467bd', edgecolor='black', alpha=0.8)
    ax2.axvline(0, color='red', linestyle='--', lw=1.2)
    ax2.axvline(tr_ls['net_return'].mean() * 100, color='green', linestyle=':', lw=1.5, label=f"Mean: {tr_ls['net_return'].mean()*100:.2f}%")
    ax2.set_title(f"Long/Short Trade Net Returns (N={len(tr_ls)})", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Net Return per Trade (%)", fontsize=11)
    ax2.set_ylabel("Trade Count", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "trade_pnl_distribution.png", dpi=300)
plt.close(fig)
print(f"Saved: {FIG_DIR / 'trade_pnl_distribution.png'}")

print("\n" + "=" * 80)
print("EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 80)

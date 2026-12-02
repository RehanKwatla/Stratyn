"""
SP-03 Controlled Exit Ablation: SENSEX Dynamic Profit Protection Experiment.
Tests:
  Config A: Original Exit Mechanism (Baseline)
  Config B: Break-even Protection (+1.5% activation -> +0.2% stop)
  Config C: Trailing Protection (+1.5% activation -> 1.0% trailing distance from peak)
  Config D: Control (Original Exit with 0% and 6% cash yield variants)
"""
import os
import json
import numpy as np
import pandas as pd

OUT_DIR = "outputs/sp03_trend_following/controlled_ablation"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load Data and Predictions
df_sensex = pd.read_csv("data/raw/SENSEX_01012016_18112026.csv")
df_sensex['parsed_date'] = pd.to_datetime(df_sensex['Date'], format='%d-%B-%Y')
df_sensex = df_sensex.sort_values('parsed_date').reset_index(drop=True)
df_sensex = df_sensex.set_index('parsed_date')

df_pred = pd.read_csv("outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv")
df_pred['decision_date'] = pd.to_datetime(df_pred['decision_date'])
df_pred['execution_date'] = pd.to_datetime(df_pred['execution_date'])

# Load original Long-Only trades to ensure identical entry points
df_orig_trades = pd.read_csv("outputs/sp03_trend_following/sensex_evaluation/sensex_trade_log_detailed.csv")
lo_orig_trades = df_orig_trades[df_orig_trades['strategy'] == 'Long-Only'].copy()

FEE = 0.0005      # 5 bps
SLIP = 0.0005     # 5 bps
RF_ANNUAL = 0.06  # 6% p.a.
rf_daily = RF_ANNUAL / 252.0

def run_overlay_backtest(overlay_type: str, credit_cash_interest: bool = False):
    """
    Runs SENSEX Long-Only backtest with identical model entry signals but different exit overlays.
    overlay_type:
      'original': Original model EXIT signals at open t+1
      'breakeven': +1.5% peak activation -> stop moved to +0.2%
      'trailing':  +1.5% peak activation -> stop trails 1.0% below peak
    """
    CAP0 = 100000.0
    cash = CAP0
    shares = 0.0
    entry_px = 0.0
    entry_idx = 0
    hold = 0
    peak_px = 0.0
    stop_px = 0.0
    stop_active = False

    trades = []
    daily_returns = []
    equity_hist = [1.0]
    dates_hist = []
    prev_eq = CAP0

    # Map decision dates to index
    dates = df_pred['decision_date'].tolist()
    next_dates = df_pred['execution_date'].tolist()
    T = len(df_pred)

    for k in range(T):
        dt = dates[k]
        next_dt = next_dates[k]
        
        # SENSEX prices for next_dt (execution bar)
        o_next = df_sensex.loc[next_dt, 'Open']
        h_next = df_sensex.loc[next_dt, 'High']
        l_next = df_sensex.loc[next_dt, 'Low']
        c_next = df_sensex.loc[next_dt, 'Close']

        action = df_pred.loc[k, 'action']
        
        # 1. Check if model signaled EXIT at close of bar k (original logic)
        # In original logic: if action == EXIT and shares > 0, exit at open of next_dt
        model_exit_at_open = (action == "EXIT" and shares > 0)
        
        if model_exit_at_open:
            px = o_next * (1.0 - SLIP)
            proceeds = shares * px
            fee_val = proceeds * FEE
            cash += proceeds - fee_val
            net_ret = (px * (1.0 - FEE)) / (entry_px * (1.0 + FEE)) - 1.0
            gross_ret = px / entry_px - 1.0
            trades.append({
                "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                "exit_date": next_dt.strftime('%Y-%m-%d'),
                "entry_price": float(entry_px),
                "exit_price": float(px),
                "bars_held": int(hold),
                "gross_return": float(gross_ret),
                "net_return": float(net_ret),
                "exit_reason": "MODEL_EXIT",
                "mfe": float((peak_px - entry_px) / entry_px) if peak_px > 0 else 0.0
            })
            shares = 0.0
            entry_px = 0.0
            hold = 0
            peak_px = 0.0
            stop_px = 0.0
            stop_active = False

        # 2. Check if model signaled BUY at close of bar k (and we are flat)
        if action == "BUY" and shares == 0:
            px = o_next * (1.0 + SLIP)
            notional = cash / (1.0 + FEE)
            shares = notional / px
            fee_val = notional * FEE
            cash -= (notional + fee_val)
            entry_px = px
            entry_idx = k
            hold = 1
            peak_px = h_next
            stop_px = 0.0
            stop_active = False

        # 3. If in position during next_dt, check intraday stop overlay (Config B & C)
        if shares > 0:
            peak_px = max(peak_px, h_next)
            unrealized_peak = (peak_px - entry_px) / entry_px

            if overlay_type in ("breakeven", "trailing"):
                # Activation threshold: +1.5% peak profit
                if unrealized_peak >= 0.015:
                    stop_active = True
                    if overlay_type == "breakeven":
                        stop_px = entry_px * (1.0 + 0.002) # +0.2% profit lock
                    elif overlay_type == "trailing":
                        trail_candidate = peak_px * (1.0 - 0.010) # 1.0% trailing distance
                        # Ratchet: stop can only move up, floor at +0.2%
                        stop_px = max(stop_px, trail_candidate, entry_px * (1.0 + 0.002))

                # Check if stop was hit on next_dt
                if stop_active and l_next <= stop_px:
                    # Intraday stop triggered!
                    # Fill price: if gapped down at open below stop, fill at open; otherwise fill at stop_px
                    raw_fill = min(o_next, stop_px)
                    px = raw_fill * (1.0 - SLIP)
                    proceeds = shares * px
                    fee_val = proceeds * FEE
                    cash += proceeds - fee_val
                    net_ret = (px * (1.0 - FEE)) / (entry_px * (1.0 + FEE)) - 1.0
                    gross_ret = px / entry_px - 1.0
                    trades.append({
                        "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                        "exit_date": next_dt.strftime('%Y-%m-%d'),
                        "entry_price": float(entry_px),
                        "exit_price": float(px),
                        "bars_held": int(hold),
                        "gross_return": float(gross_ret),
                        "net_return": float(net_ret),
                        "exit_reason": f"DYNAMIC_STOP_{overlay_type.upper()}",
                        "mfe": float((peak_px - entry_px) / entry_px)
                    })
                    shares = 0.0
                    entry_px = 0.0
                    hold = 0
                    peak_px = 0.0
                    stop_px = 0.0
                    stop_active = False

        # 4. End-of-day portfolio accounting
        if shares == 0 and credit_cash_interest:
            cash *= (1.0 + rf_daily)

        eq = cash + (shares * c_next)
        day_ret = eq / prev_eq - 1.0
        daily_returns.append(day_ret)
        prev_eq = eq
        equity_hist.append(eq / CAP0)
        dates_hist.append(next_dt)

        if shares > 0:
            hold += 1

    tr_df = pd.DataFrame(trades)
    r_arr = np.array(daily_returns)
    eq_arr = np.array(equity_hist)
    
    # Compute metrics
    n = len(r_arr)
    years = n / 252.0
    tot_ret = float(eq_arr[-1] - 1.0)
    cagr = float(eq_arr[-1] ** (1.0 / years) - 1.0) if years > 0 and eq_arr[-1] > 0 else float("nan")
    sd = float(r_arr.std(ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252))
    excess = r_arr - rf_daily
    sharpe = float((excess.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0
    downside_sd = float(np.sqrt((np.minimum(excess, 0.0) ** 2).mean()))
    sortino = float((excess.mean() / downside_sd) * np.sqrt(252)) if downside_sd > 0 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq_arr]))[1:]
    drawdowns = eq_arr / peak - 1.0
    max_dd = float(drawdowns.min())
    
    n_trades = len(tr_df)
    win_trades = tr_df[tr_df['net_return'] > 0] if n_trades else pd.DataFrame()
    loss_trades = tr_df[tr_df['net_return'] < 0] if n_trades else pd.DataFrame()
    win_rate = float(len(win_trades) / n_trades) if n_trades else float("nan")
    pf = float(win_trades['net_return'].sum() / abs(loss_trades['net_return'].sum())) if len(loss_trades) and loss_trades['net_return'].sum() < 0 else float("nan")

    return {
        "overlay": overlay_type,
        "cash_interest": credit_cash_interest,
        "total_return": tot_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": pf,
        "trades_df": tr_df,
        "equity": eq_arr,
        "returns": r_arr
    }

# Run all 4 configurations
print("Running Controlled Exit Ablations...")
res_A = run_overlay_backtest("original", credit_cash_interest=False)
res_B = run_overlay_backtest("breakeven", credit_cash_interest=False)
res_C = run_overlay_backtest("trailing", credit_cash_interest=False)
res_D = run_overlay_backtest("original", credit_cash_interest=False) # Control

# Also run with 6% cash interest to test combined impact
res_A_cash = run_overlay_backtest("original", credit_cash_interest=True)
res_B_cash = run_overlay_backtest("breakeven", credit_cash_interest=True)
res_C_cash = run_overlay_backtest("trailing", credit_cash_interest=True)

# Compile results table
results = []
for name, r in [
    ("Config A (Original Exit)", res_A),
    ("Config B (Break-Even Stop: +1.5% act -> +0.2% stop)", res_B),
    ("Config C (Trailing Stop: +1.5% act -> 1.0% trail)", res_C),
    ("Config D (Control: Original Exit)", res_D),
    ("Config A + 6% Cash Sweeping", res_A_cash),
    ("Config B + 6% Cash Sweeping", res_B_cash),
    ("Config C + 6% Cash Sweeping", res_C_cash),
]:
    results.append({
        "Configuration": name,
        "Total Return": f"{r['total_return']*100:.2f}%",
        "CAGR": f"{r['cagr']*100:.2f}%",
        "Ann. Volatility": f"{r['ann_vol']*100:.2f}%",
        "Sharpe (rf=6%)": f"{r['sharpe']:.3f}",
        "Sortino (rf=6%)": f"{r['sortino']:.3f}",
        "Max Drawdown": f"{r['max_drawdown']*100:.2f}%",
        "Trade Count": r['n_trades'],
        "Win Rate": f"{r['win_rate']*100:.2f}%",
        "Profit Factor": f"{r['profit_factor']:.3f}",
    })

df_res = pd.DataFrame(results)
print("\n=== CONTROLLED EXIT ABLATION RESULTS (SENSEX) ===")
print(df_res.to_string(index=False))
df_res.to_csv(f"{OUT_DIR}/sensex_exit_ablation_results.csv", index=False)

# Save trade logs for configs
res_B['trades_df'].to_csv(f"{OUT_DIR}/trades_config_B_breakeven.csv", index=False)
res_C['trades_df'].to_csv(f"{OUT_DIR}/trades_config_C_trailing.csv", index=False)
print(f"Saved ablation results to {OUT_DIR}/sensex_exit_ablation_results.csv")

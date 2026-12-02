"""
SP-03 Controlled Exit Ablation: Individual Equities (Top 20 Bluechips) Experiment.
Directly tests Hypothesis 1 (Dynamic Exits) & Hypothesis 2 (Equities vs Index).
"""
import os
import json
import pickle
import time
import torch
import numpy as np
import pandas as pd

from sp03_model import TrendFollowingPolicyNet, TrendFollowingPolicy
from sp03_features import (
    FEATURE_COLUMNS, build_features, valid_action_mask, encode_static, 
    ACTION_NAMES, HOLD, BUY, SELL, EXIT
)

OUT_DIR = "outputs/sp03_trend_following/controlled_ablation"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load Configurations & Artifacts
with open("outputs/sp03_trend_following/indian_market_run_001/trend_following_config.json") as f:
    config = json.load(f)
with open("outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl", "rb") as f:
    preprocessing = pickle.load(f)

ckpt_path = "outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt"
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
net = TrendFollowingPolicyNet(**config["model"])
net.load_state_dict(ckpt["model_state_dict"])
policy = TrendFollowingPolicy(net, config, preprocessing, device="cpu")

# 2. Load Bluechips and Benchmark
top20_df = pd.read_pickle("data/raw/top20_bluechips.pkl")
bench_df = pd.read_pickle("data/raw/nifty50_benchmark.pkl")

# Test period bounds from config
START_TEST = pd.Timestamp("2022-07-27")
END_TEST = pd.Timestamp("2026-10-23")

# Build features for each symbol
symbols = sorted(top20_df["symbol"].unique())
print(f"Building features for {len(symbols)} bluechip equities...")

feat_by_sym = {}
ohlcv_by_sym = {}

for sym in symbols:
    s_df = top20_df[top20_df["symbol"] == sym].copy()
    s_df = s_df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    s_df = s_df.set_index("date").sort_index()
    f_df = build_features(s_df, bench_df)
    feat_by_sym[sym] = f_df[FEATURE_COLUMNS]
    ohlcv_by_sym[sym] = s_df[["Open", "High", "Low", "Close", "Volume"]]

# Get aligned test dates
common_dates = None
for sym in symbols:
    d = feat_by_sym[sym].loc[START_TEST:END_TEST].index
    if common_dates is None:
        common_dates = d
    else:
        common_dates = common_dates.intersection(d)

test_dates = common_dates.sort_values()
print(f"Aligned test dates: {len(test_dates)} bars ({test_dates[0].date()} to {test_dates[-1].date()})")

FEE = 0.0005
SLIP = 0.0005
RF_ANNUAL = 0.06
rf_daily = RF_ANNUAL / 252.0
L = 30
MAX_POS_FRAC = 0.10

def run_equity_portfolio_backtest(overlay_type: str, credit_cash_interest: bool = False):
    CAP0 = 100000.0
    cash = CAP0
    S = len(symbols)
    shares = np.zeros(S, dtype=float)
    entry_px = np.zeros(S, dtype=float)
    entry_k = np.zeros(S, dtype=int)
    hold = np.zeros(S, dtype=int)
    peak_px = np.zeros(S, dtype=float)
    stop_px = np.zeros(S, dtype=float)
    stop_active = np.zeros(S, dtype=bool)

    trades = []
    equity_hist = [1.0]
    daily_returns = []
    prev_eq = CAP0
    T = len(test_dates)

    for k in range(T - 1):
        dt = test_dates[k]
        next_dt = test_dates[k + 1]

        # 1. State for each stock
        pos = np.sign(shares).astype(int)
        closes_k = np.array([float(ohlcv_by_sym[s].loc[dt, 'Close']) for s in symbols])
        pnl = np.where(pos != 0, (closes_k / np.where(entry_px > 0, entry_px, 1.0) - 1.0), 0.0)
        pnl = np.nan_to_num(pnl, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # Batch sequence extraction
        seq_batch = []
        for s in symbols:
            f_df = feat_by_sym[s]
            loc = f_df.index.get_loc(dt)
            w = f_df.iloc[loc - L + 1 : loc + 1].to_numpy(dtype=np.float32)
            seq_batch.append(w)
        seq_batch = np.stack(seq_batch, axis=0)

        # Inference
        state = {
            "sequence": seq_batch,
            "position": pos,
            "profile": [0.5, 0.5, 0.5],
            "unrealized_pnl": pnl,
            "holding_bars": hold.astype(np.float32)
        }
        res = policy.predict(state)
        probs = res["action_probs"] # (S, 4)
        valid = valid_action_mask(pos, allow_short=False)
        masked_probs = np.where(valid, probs, -1.0)
        action = masked_probs.argmax(axis=1) # (S,)
        conf = probs[np.arange(S), action]

        # Prices at next_dt
        o_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Open']) for s in symbols])
        h_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'High']) for s in symbols])
        l_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Low']) for s in symbols])
        c_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Close']) for s in symbols])

        # 2. Exits at open (Model EXIT)
        for s in range(S):
            if action[s] == EXIT and shares[s] > 0:
                px = o_next[s] * (1.0 - SLIP)
                proceeds = shares[s] * px
                fee_val = proceeds * FEE
                cash += proceeds - fee_val
                net_ret = (px * (1.0 - FEE)) / (entry_px[s] * (1.0 + FEE)) - 1.0
                trades.append({
                    "symbol": symbols[s],
                    "entry_date": test_dates[entry_k[s]].strftime('%Y-%m-%d'),
                    "exit_date": next_dt.strftime('%Y-%m-%d'),
                    "entry_price": float(entry_px[s]),
                    "exit_price": float(px),
                    "bars_held": int(hold[s]),
                    "net_return": float(net_ret),
                    "exit_reason": "MODEL_EXIT",
                    "mfe": float((peak_px[s] - entry_px[s]) / entry_px[s])
                })
                shares[s] = 0.0
                entry_px[s] = 0.0
                hold[s] = 0
                peak_px[s] = 0.0
                stop_px[s] = 0.0
                stop_active[s] = False

        # 3. Entries at open
        equity_open = cash + float((shares * o_next).sum())
        buy_candidates = [s for s in np.argsort(-conf) if action[s] == BUY and shares[s] == 0]
        for s in buy_candidates:
            target_notional = MAX_POS_FRAC * equity_open
            notional = min(target_notional, cash / (1.0 + FEE))
            if notional < 0.01 * equity_open:
                continue
            px = o_next[s] * (1.0 + SLIP)
            sh = notional / px
            fee_val = notional * FEE
            cash -= (notional + fee_val)
            shares[s] = sh
            entry_px[s] = px
            entry_k[s] = k + 1
            hold[s] = 1
            peak_px[s] = h_next[s]
            stop_px[s] = 0.0
            stop_active[s] = False

        # 4. Intraday Stop Overlay (during next_dt)
        if overlay_type in ("breakeven", "trailing"):
            for s in range(S):
                if shares[s] > 0:
                    peak_px[s] = max(peak_px[s], h_next[s])
                    unrealized_peak = (peak_px[s] - entry_px[s]) / entry_px[s]
                    if unrealized_peak >= 0.015:
                        stop_active[s] = True
                        if overlay_type == "breakeven":
                            stop_px[s] = entry_px[s] * (1.0 + 0.002)
                        elif overlay_type == "trailing":
                            trail_cand = peak_px[s] * (1.0 - 0.010)
                            stop_px[s] = max(stop_px[s], trail_cand, entry_px[s] * (1.0 + 0.002))

                    if stop_active[s] and l_next[s] <= stop_px[s]:
                        raw_fill = min(o_next[s], stop_px[s])
                        px = raw_fill * (1.0 - SLIP)
                        proceeds = shares[s] * px
                        fee_val = proceeds * FEE
                        cash += proceeds - fee_val
                        net_ret = (px * (1.0 - FEE)) / (entry_px[s] * (1.0 + FEE)) - 1.0
                        trades.append({
                            "symbol": symbols[s],
                            "entry_date": test_dates[entry_k[s]].strftime('%Y-%m-%d'),
                            "exit_date": next_dt.strftime('%Y-%m-%d'),
                            "entry_price": float(entry_px[s]),
                            "exit_price": float(px),
                            "bars_held": int(hold[s]),
                            "net_return": float(net_ret),
                            "exit_reason": f"DYNAMIC_STOP_{overlay_type.upper()}",
                            "mfe": float((peak_px[s] - entry_px[s]) / entry_px[s])
                        })
                        shares[s] = 0.0
                        entry_px[s] = 0.0
                        hold[s] = 0
                        peak_px[s] = 0.0
                        stop_px[s] = 0.0
                        stop_active[s] = False

        # 5. End of Day
        if credit_cash_interest:
            cash *= (1.0 + rf_daily * max(0.0, cash / (cash + float((shares * c_next).sum()))))

        eq = cash + float((shares * c_next).sum())
        day_ret = eq / prev_eq - 1.0
        daily_returns.append(day_ret)
        prev_eq = eq
        equity_hist.append(eq / CAP0)

        for s in range(S):
            if shares[s] > 0:
                hold[s] += 1

    tr_df = pd.DataFrame(trades)
    r_arr = np.array(daily_returns)
    eq_arr = np.array(equity_hist)
    n = len(r_arr)
    years = n / 252.0
    tot_ret = float(eq_arr[-1] - 1.0)
    cagr = float(eq_arr[-1] ** (1.0 / years) - 1.0) if years > 0 and eq_arr[-1] > 0 else float("nan")
    sd = float(r_arr.std(ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252))
    excess = r_arr - rf_daily
    sharpe = float((excess.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0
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
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": pf,
        "trades_df": tr_df
    }

print("Running Top-20 Bluechips Ablations...")
res_eq_A = run_equity_portfolio_backtest("original", credit_cash_interest=False)
res_eq_B = run_equity_portfolio_backtest("breakeven", credit_cash_interest=False)
res_eq_C = run_equity_portfolio_backtest("trailing", credit_cash_interest=False)

res_eq_A_cash = run_equity_portfolio_backtest("original", credit_cash_interest=True)
res_eq_B_cash = run_equity_portfolio_backtest("breakeven", credit_cash_interest=True)
res_eq_C_cash = run_equity_portfolio_backtest("trailing", credit_cash_interest=True)

eq_results = []
for name, r in [
    ("Top-20 Equities: Config A (Original Exit)", res_eq_A),
    ("Top-20 Equities: Config B (Break-Even Stop: +1.5% act -> +0.2% stop)", res_eq_B),
    ("Top-20 Equities: Config C (Trailing Stop: +1.5% act -> 1.0% trail)", res_eq_C),
    ("Top-20 Equities: Config A + 6% Cash Sweeping", res_eq_A_cash),
    ("Top-20 Equities: Config B + 6% Cash Sweeping", res_eq_B_cash),
    ("Top-20 Equities: Config C + 6% Cash Sweeping", res_eq_C_cash),
]:
    eq_results.append({
        "Configuration": name,
        "Total Return": f"{r['total_return']*100:.2f}%",
        "CAGR": f"{r['cagr']*100:.2f}%",
        "Ann. Volatility": f"{r['ann_vol']*100:.2f}%",
        "Sharpe (rf=6%)": f"{r['sharpe']:.3f}",
        "Max Drawdown": f"{r['max_drawdown']*100:.2f}%",
        "Trade Count": r['n_trades'],
        "Win Rate": f"{r['win_rate']*100:.2f}%",
        "Profit Factor": f"{r['profit_factor']:.3f}",
    })

df_eq_res = pd.DataFrame(eq_results)
print("\n=== CONTROLLED EXIT ABLATION RESULTS (TOP 20 EQUITIES) ===")
print(df_eq_res.to_string(index=False))
df_eq_res.to_csv(f"{OUT_DIR}/bluechips_exit_ablation_results.csv", index=False)

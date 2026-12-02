"""
SP-03 Phase 5: Volatility-Adaptive Risk Management and Portfolio Validation.
Comprehensive evaluation across SENSEX and Top-20 Bluechips Equities.
Tests Configs A, B, C (1.5, 2.0, 2.5, 3.0 ATR), D (1.5, 2.0, 2.5, 3.0 ATR), E (Combined), F (Model + ATR).
"""
import os
import json
import pickle
import numpy as np
import pandas as pd

OUT_DIR = "outputs/sp03_trend_following/volatility_adaptive_risk"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. Load Data
# -------------------------------------------------------------
# SENSEX
df_sensex = pd.read_csv("data/raw/SENSEX_01012016_18112026.csv")
df_sensex['parsed_date'] = pd.to_datetime(df_sensex['Date'], format='%d-%B-%Y')
df_sensex = df_sensex.sort_values('parsed_date').reset_index(drop=True)
df_sensex = df_sensex.set_index('parsed_date')

# Calculate causal Wilder's ATR(14) for SENSEX
h = df_sensex['High']
l = df_sensex['Low']
c = df_sensex['Close']
prev_c = c.shift(1)
tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
atr14_series = tr.ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
df_sensex['atr14'] = atr14_series

# SENSEX predictions
df_sensex_pred = pd.read_csv("outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv")
df_sensex_pred['decision_date'] = pd.to_datetime(df_sensex_pred['decision_date'])
df_sensex_pred['execution_date'] = pd.to_datetime(df_sensex_pred['execution_date'])

FEE = 0.0005      # 5 bps
SLIP = 0.0005     # 5 bps
RF_ANNUAL = 0.06  # 6% p.a.
rf_daily = RF_ANNUAL / 252.0

# -------------------------------------------------------------
# 2. Single-Instrument SENSEX Simulation Engine
# -------------------------------------------------------------
def simulate_sensex_strategy(config_name: str, params: dict, credit_cash_interest: bool = False):
    """
    config_name:
      'A': Baseline (Original model EXIT only)
      'B': Break-even (+1.5% act -> +0.2% stop)
      'C': ATR Initial Stop (M * ATR14 initial stop, with or without model exit)
      'D': ATR Trailing Stop (M * ATR14 trailing stop)
      'E': Combined (Initial ATR stop -> break-even -> trailing)
      'F': Model EXIT + ATR Stop (Model EXIT active + ATR protective stop)
    """
    CAP0 = 100000.0
    cash = CAP0
    shares = 0.0
    entry_px = 0.0
    entry_idx = 0
    hold = 0
    peak_px = 0.0
    stop_px = 0.0
    initial_atr = 0.0
    stop_active = False

    trades = []
    equity_hist = [1.0]
    daily_returns = []
    prev_eq = CAP0
    T = len(df_sensex_pred)

    dates = df_sensex_pred['decision_date'].tolist()
    next_dates = df_sensex_pred['execution_date'].tolist()

    for k in range(T):
        dt = dates[k]
        next_dt = next_dates[k]

        o_next = df_sensex.loc[next_dt, 'Open']
        h_next = df_sensex.loc[next_dt, 'High']
        l_next = df_sensex.loc[next_dt, 'Low']
        c_next = df_sensex.loc[next_dt, 'Close']
        atr_next = df_sensex.loc[next_dt, 'atr14']

        action = df_sensex_pred.loc[k, 'action']

        # 1. Check Model EXIT at open of next_dt (if model exit is enabled)
        model_exit_enabled = params.get("use_model_exit", True)
        if model_exit_enabled and action == "EXIT" and shares > 0:
            px = o_next * (1.0 - SLIP)
            proceeds = shares * px
            fee_val = proceeds * FEE
            cash += proceeds - fee_val
            net_ret = (px * (1.0 - FEE)) / (entry_px * (1.0 + FEE)) - 1.0
            trades.append({
                "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                "exit_date": next_dt.strftime('%Y-%m-%d'),
                "entry_price": float(entry_px),
                "exit_price": float(px),
                "bars_held": int(hold),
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

        # 2. Check Model BUY at open of next_dt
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
            initial_atr = df_sensex.loc[dt, 'atr14'] # known at decision close
            stop_active = False

            # Set initial stop based on config
            cfg = params.get("type")
            if cfg == "C": # ATR Initial Stop
                m = params.get("multiplier", 2.0)
                stop_px = entry_px - m * initial_atr
                stop_active = True
            elif cfg == "D": # ATR Trailing Stop
                m = params.get("multiplier", 2.0)
                stop_px = peak_px - m * initial_atr
                stop_active = True
            elif cfg == "E": # Combined
                m = params.get("initial_multiplier", 2.0)
                stop_px = entry_px - m * initial_atr
                stop_active = True
            elif cfg == "F": # Model + ATR
                m = params.get("multiplier", 2.0)
                stop_px = entry_px - m * initial_atr
                stop_active = True
            elif cfg == "B": # Break-even
                stop_px = 0.0
                stop_active = False
            else:
                stop_px = 0.0
                stop_active = False

        # 3. Intraday Stop Checking (during next_dt)
        if shares > 0:
            peak_px = max(peak_px, h_next)
            unrealized_peak = (peak_px - entry_px) / entry_px
            cfg = params.get("type")

            # Update stop levels dynamically
            if cfg == "B":
                if unrealized_peak >= 0.015:
                    stop_active = True
                    stop_px = entry_px * (1.0 + 0.002)
            elif cfg == "D":
                m = params.get("multiplier", 2.0)
                trail_cand = peak_px - m * atr_next
                stop_px = max(stop_px, trail_cand) # ratchet up only
            elif cfg == "E":
                # Combined: initial stop at entry_px - initial_m * atr
                # if profit >= 1.5%, ratchet to break-even (+0.2%)
                # if profit >= 2.5%, trail by 2.0 * ATR
                if unrealized_peak >= 0.025:
                    trail_cand = peak_px - 2.0 * atr_next
                    stop_px = max(stop_px, trail_cand, entry_px * 1.002)
                elif unrealized_peak >= 0.015:
                    stop_px = max(stop_px, entry_px * 1.002)
            elif cfg == "F":
                # Trailing or initial ATR stop concurrently with model exit
                m = params.get("multiplier", 2.0)
                is_trailing = params.get("trailing", False)
                if is_trailing:
                    trail_cand = peak_px - m * atr_next
                    stop_px = max(stop_px, trail_cand)

            # Check if stop touched during next_dt
            if stop_active and l_next <= stop_px:
                raw_fill = min(o_next, stop_px)
                px = raw_fill * (1.0 - SLIP)
                proceeds = shares * px
                fee_val = proceeds * FEE
                cash += proceeds - fee_val
                net_ret = (px * (1.0 - FEE)) / (entry_px * (1.0 + FEE)) - 1.0
                trades.append({
                    "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                    "exit_date": next_dt.strftime('%Y-%m-%d'),
                    "entry_price": float(entry_px),
                    "exit_price": float(px),
                    "bars_held": int(hold),
                    "net_return": float(net_ret),
                    "exit_reason": f"STOP_{cfg}",
                    "mfe": float((peak_px - entry_px) / entry_px)
                })
                shares = 0.0
                entry_px = 0.0
                hold = 0
                peak_px = 0.0
                stop_px = 0.0
                stop_active = False

        # 4. End of Day Accounting
        if shares == 0 and credit_cash_interest:
            cash *= (1.0 + rf_daily)

        eq = cash + (shares * c_next)
        day_ret = eq / prev_eq - 1.0
        daily_returns.append(day_ret)
        prev_eq = eq
        equity_hist.append(eq / CAP0)

        if shares > 0:
            hold += 1

    tr_df = pd.DataFrame(trades)
    r_arr = np.array(daily_returns)
    eq_arr = np.array(equity_hist)

    n = len(r_arr)
    years = n / 252.0
    tot_ret = float(eq_arr[-1] - 1.0)
    cagr = float(eq_arr[-1] ** (1.0 / years) - 1.0) if years > 0 and eq_arr[-1] > 0 else float("nan")
    sd = float(r_arr.std(ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252))

    # Both Sharpe conventions
    excess = r_arr - rf_daily
    sharpe_excess = float((excess.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0
    sharpe_absolute = float((r_arr.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0

    peak = np.maximum.accumulate(np.concatenate([[1.0], eq_arr]))[1:]
    drawdowns = eq_arr / peak - 1.0
    max_dd = float(drawdowns.min())

    n_trades = len(tr_df)
    win_trades = tr_df[tr_df['net_return'] > 0] if n_trades else pd.DataFrame()
    loss_trades = tr_df[tr_df['net_return'] < 0] if n_trades else pd.DataFrame()
    win_rate = float(len(win_trades) / n_trades) if n_trades else float("nan")
    pf = float(win_trades['net_return'].sum() / abs(loss_trades['net_return'].sum())) if len(loss_trades) and loss_trades['net_return'].sum() < 0 else float("nan")

    return {
        "config_name": config_name,
        "total_return": tot_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe_excess_rf": sharpe_excess,
        "sharpe_absolute": sharpe_absolute,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": pf,
        "trades_df": tr_df,
        "equity": eq_arr
    }

# -------------------------------------------------------------
# 3. Run SENSEX Experiment Suite
# -------------------------------------------------------------
print("Running Volatility-Adaptive Risk Management Experiments on BSE SENSEX...")

sensex_configs = [
    ("Config A (Original Baseline)", {"type": "A", "use_model_exit": True}),
    ("Config B (Break-Even Overlay: +1.5% -> +0.2%)", {"type": "B", "use_model_exit": True}),
    # Config C: ATR Initial Stop (with Model Exit)
    ("Config C1: 1.5x ATR Initial Stop", {"type": "C", "multiplier": 1.5, "use_model_exit": True}),
    ("Config C2: 2.0x ATR Initial Stop", {"type": "C", "multiplier": 2.0, "use_model_exit": True}),
    ("Config C3: 2.5x ATR Initial Stop", {"type": "C", "multiplier": 2.5, "use_model_exit": True}),
    ("Config C4: 3.0x ATR Initial Stop", {"type": "C", "multiplier": 3.0, "use_model_exit": True}),
    # Config D: ATR Trailing Stop (Pure Trailing, Model Exit disabled to test pure stop)
    ("Config D1: 1.5x ATR Pure Trailing", {"type": "D", "multiplier": 1.5, "use_model_exit": False}),
    ("Config D2: 2.0x ATR Pure Trailing", {"type": "D", "multiplier": 2.0, "use_model_exit": False}),
    ("Config D3: 2.5x ATR Pure Trailing", {"type": "D", "multiplier": 2.5, "use_model_exit": False}),
    ("Config D4: 3.0x ATR Pure Trailing", {"type": "D", "multiplier": 3.0, "use_model_exit": False}),
    # Config E: Combined (2.0x ATR initial -> Break-even at +1.5% -> Trailing at +2.5%)
    ("Config E: Combined ATR Initial + Break-Even + Trailing", {"type": "E", "initial_multiplier": 2.0, "use_model_exit": True}),
    # Config F: Model EXIT + ATR Trailing Protection
    ("Config F1: Model EXIT + 2.0x ATR Trailing", {"type": "F", "multiplier": 2.0, "trailing": True, "use_model_exit": True}),
    ("Config F2: Model EXIT + 2.5x ATR Trailing", {"type": "F", "multiplier": 2.5, "trailing": True, "use_model_exit": True}),
    ("Config F3: Model EXIT + 3.0x ATR Trailing", {"type": "F", "multiplier": 3.0, "trailing": True, "use_model_exit": True}),
]

sensex_results = []
for name, p in sensex_configs:
    # Run without cash interest
    res_no = simulate_sensex_strategy(name, p, credit_cash_interest=False)
    # Run with 6% cash sweeping
    res_cash = simulate_sensex_strategy(name, p, credit_cash_interest=True)
    
    sensex_results.append({
        "Configuration": name,
        "Total Return": f"{res_no['total_return']*100:.2f}%",
        "CAGR": f"{res_no['cagr']*100:.2f}%",
        "Ann. Vol": f"{res_no['ann_vol']*100:.2f}%",
        "Max DD": f"{res_no['max_drawdown']*100:.2f}%",
        "Trades": res_no['n_trades'],
        "Win Rate": f"{res_no['win_rate']*100:.2f}%",
        "Profit Factor": f"{res_no['profit_factor']:.3f}",
        "Sharpe (rf=6%)": f"{res_no['sharpe_excess_rf']:.3f}",
        "Sharpe (rf=0%)": f"{res_no['sharpe_absolute']:.3f}",
        "Total Ret (+6% Cash)": f"{res_cash['total_return']*100:.2f}%",
        "CAGR (+6% Cash)": f"{res_cash['cagr']*100:.2f}%",
        "Max DD (+6% Cash)": f"{res_cash['max_drawdown']*100:.2f}%",
        "Sharpe (+6% Cash, rf=6%)": f"{res_cash['sharpe_excess_rf']:.3f}",
        "Sharpe (+6% Cash, rf=0%)": f"{res_cash['sharpe_absolute']:.3f}",
        "Sharpe (+6% Cash, rf=6%)": f"{res_cash['sharpe_excess_rf']:.3f}",
        "Sharpe (+6% Cash, rf=0%)": f"{res_cash['sharpe_absolute']:.3f}",
    })

df_sensex_res = pd.DataFrame(sensex_results)
print("\n=== BSE SENSEX VOLATILITY-ADAPTIVE ABLATION RESULTS ===")
print(df_sensex_res[['Configuration', 'Total Return', 'CAGR', 'Max DD', 'Trades', 'Win Rate', 'Profit Factor', 'Total Ret (+6% Cash)']].to_string(index=False))
df_sensex_res.to_csv(f"{OUT_DIR}/sensex_volatility_adaptive_results.csv", index=False)

# -------------------------------------------------------------
# 4. Multi-Asset Equities Simulation Engine (Top-20 Bluechips)
# -------------------------------------------------------------
print("\nLoading Top-20 Bluechips and Running Equities Volatility-Adaptive Ablations...")
top20_df = pd.read_pickle("data/raw/top20_bluechips.pkl")
bench_df = pd.read_pickle("data/raw/nifty50_benchmark.pkl")

# Calculate ATR(14) for all 20 bluechips
symbols = sorted(top20_df["symbol"].unique())
ohlcv_by_sym = {}
START_TEST = pd.Timestamp("2022-07-27")
END_TEST = pd.Timestamp("2026-10-23")

for sym in symbols:
    s_df = top20_df[top20_df["symbol"] == sym].copy()
    s_df = s_df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    s_df = s_df.set_index("date").sort_index()
    sh = s_df['High']
    sl = s_df['Low']
    sc = s_df['Close']
    sprev = sc.shift(1)
    str_val = pd.concat([sh - sl, (sh - sprev).abs(), (sl - sprev).abs()], axis=1).max(axis=1)
    s_df['atr14'] = str_val.ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()
    ohlcv_by_sym[sym] = s_df

# Load pre-built predictions for Top-20 Bluechips (from previous test run or run_bluechips_ablation.py)
# To be strictly causal, run simulation using feature matrix and policy inference
from sp03_model import TrendFollowingPolicyNet, TrendFollowingPolicy
from sp03_features import FEATURE_COLUMNS, build_features, valid_action_mask, HOLD, BUY, SELL, EXIT

with open("outputs/sp03_trend_following/indian_market_run_001/trend_following_config.json") as f:
    config = json.load(f)
with open("outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl", "rb") as f:
    preprocessing = pickle.load(f)

import torch
ckpt = torch.load("outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt", map_location="cpu", weights_only=False)
net = TrendFollowingPolicyNet(**config["model"])
net.load_state_dict(ckpt["model_state_dict"])
policy = TrendFollowingPolicy(net, config, preprocessing, device="cpu")

feat_by_sym = {}
for sym in symbols:
    f_df = build_features(ohlcv_by_sym[sym][["Open", "High", "Low", "Close", "Volume"]], bench_df)
    feat_by_sym[sym] = f_df[FEATURE_COLUMNS]

common_dates = None
for sym in symbols:
    d = feat_by_sym[sym].loc[START_TEST:END_TEST].index
    common_dates = d if common_dates is None else common_dates.intersection(d)
test_dates = common_dates.sort_values()

MAX_POS_FRAC = 0.10
L = 30

def simulate_equity_portfolio(config_name: str, params: dict, credit_cash_interest: bool = False):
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

        pos = np.sign(shares).astype(int)
        closes_k = np.array([float(ohlcv_by_sym[s].loc[dt, 'Close']) for s in symbols])
        pnl = np.where(pos != 0, (closes_k / np.where(entry_px > 0, entry_px, 1.0) - 1.0), 0.0)
        pnl = np.nan_to_num(pnl, nan=0.0).astype(np.float32)

        seq_batch = []
        for s in symbols:
            f_df = feat_by_sym[s]
            loc = f_df.index.get_loc(dt)
            w = f_df.iloc[loc - L + 1 : loc + 1].to_numpy(dtype=np.float32)
            seq_batch.append(w)
        seq_batch = np.stack(seq_batch, axis=0)

        state = {
            "sequence": seq_batch,
            "position": pos,
            "profile": [0.5, 0.5, 0.5],
            "unrealized_pnl": pnl,
            "holding_bars": hold.astype(np.float32)
        }
        res = policy.predict(state)
        probs = res["action_probs"]
        valid = valid_action_mask(pos, allow_short=False)
        action = np.where(valid, probs, -1.0).argmax(axis=1)
        conf = probs[np.arange(S), action]

        o_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Open']) for s in symbols])
        h_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'High']) for s in symbols])
        l_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Low']) for s in symbols])
        c_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'Close']) for s in symbols])
        atr_next = np.array([float(ohlcv_by_sym[s].loc[next_dt, 'atr14']) for s in symbols])
        atr_k = np.array([float(ohlcv_by_sym[s].loc[dt, 'atr14']) for s in symbols])

        # 1. Model Exits at Open
        model_exit_enabled = params.get("use_model_exit", True)
        for s in range(S):
            if model_exit_enabled and action[s] == EXIT and shares[s] > 0:
                px = o_next[s] * (1.0 - SLIP)
                proceeds = shares[s] * px
                fee_val = proceeds * FEE
                cash += proceeds - fee_val
                net_ret = (px * (1.0 - FEE)) / (entry_px[s] * (1.0 + FEE)) - 1.0
                trades.append({
                    "symbol": symbols[s], "entry_date": test_dates[entry_k[s]].strftime('%Y-%m-%d'),
                    "exit_date": next_dt.strftime('%Y-%m-%d'), "entry_price": float(entry_px[s]),
                    "exit_price": float(px), "bars_held": int(hold[s]), "net_return": float(net_ret),
                    "exit_reason": "MODEL_EXIT", "mfe": float((peak_px[s] - entry_px[s]) / entry_px[s])
                })
                shares[s] = 0.0
                entry_px[s] = 0.0
                hold[s] = 0
                peak_px[s] = 0.0
                stop_px[s] = 0.0
                stop_active[s] = False

        # 2. Entries at Open
        equity_open = cash + float((shares * o_next).sum())
        buy_candidates = [s for s in np.argsort(-conf) if action[s] == BUY and shares[s] == 0]
        cfg = params.get("type")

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
            
            # Initial stop setup
            if cfg == "C": # Initial ATR Stop
                m = params.get("multiplier", 2.0)
                stop_px[s] = entry_px[s] - m * atr_k[s]
                stop_active[s] = True
            elif cfg == "D": # Trailing ATR Stop
                m = params.get("multiplier", 2.0)
                stop_px[s] = peak_px[s] - m * atr_k[s]
                stop_active[s] = True
            elif cfg == "E": # Combined
                m = params.get("initial_multiplier", 2.0)
                stop_px[s] = entry_px[s] - m * atr_k[s]
                stop_active[s] = True
            elif cfg == "F": # Model + ATR Trailing
                m = params.get("multiplier", 2.5)
                stop_px[s] = entry_px[s] - m * atr_k[s]
                stop_active[s] = True
            elif cfg == "B":
                stop_px[s] = 0.0
                stop_active[s] = False
            else:
                stop_px[s] = 0.0
                stop_active[s] = False

        # 3. Intraday Stop Checking (during next_dt)
        for s in range(S):
            if shares[s] > 0:
                peak_px[s] = max(peak_px[s], h_next[s])
                unrealized_peak = (peak_px[s] - entry_px[s]) / entry_px[s]

                if cfg == "B":
                    if unrealized_peak >= 0.015:
                        stop_active[s] = True
                        stop_px[s] = entry_px[s] * 1.002
                elif cfg == "D":
                    m = params.get("multiplier", 2.0)
                    trail_cand = peak_px[s] - m * atr_next[s]
                    stop_px[s] = max(stop_px[s], trail_cand)
                elif cfg == "E":
                    # Combined: Initial 2.0 ATR, break-even at +1.5%, trail at +2.5%
                    if unrealized_peak >= 0.025:
                        trail_cand = peak_px[s] - 2.0 * atr_next[s]
                        stop_px[s] = max(stop_px[s], trail_cand, entry_px[s] * 1.002)
                    elif unrealized_peak >= 0.015:
                        stop_px[s] = max(stop_px[s], entry_px[s] * 1.002)
                elif cfg == "F":
                    m = params.get("multiplier", 2.5)
                    is_trailing = params.get("trailing", True)
                    if is_trailing:
                        trail_cand = peak_px[s] - m * atr_next[s]
                        stop_px[s] = max(stop_px[s], trail_cand)

                # Stop execution
                if stop_active[s] and l_next[s] <= stop_px[s]:
                    raw_fill = min(o_next[s], stop_px[s])
                    px = raw_fill * (1.0 - SLIP)
                    proceeds = shares[s] * px
                    fee_val = proceeds * FEE
                    cash += proceeds - fee_val
                    net_ret = (px * (1.0 - FEE)) / (entry_px[s] * (1.0 + FEE)) - 1.0
                    trades.append({
                        "symbol": symbols[s], "entry_date": test_dates[entry_k[s]].strftime('%Y-%m-%d'),
                        "exit_date": next_dt.strftime('%Y-%m-%d'), "entry_price": float(entry_px[s]),
                        "exit_price": float(px), "bars_held": int(hold[s]), "net_return": float(net_ret),
                        "exit_reason": f"STOP_{cfg}", "mfe": float((peak_px[s] - entry_px[s]) / entry_px[s])
                    })
                    shares[s] = 0.0
                    entry_px[s] = 0.0
                    hold[s] = 0
                    peak_px[s] = 0.0
                    stop_px[s] = 0.0
                    stop_active[s] = False

        # 4. End of Day Accounting
        c_eval = np.where(np.isnan(c_next), o_next, c_next)
        if credit_cash_interest:
            tot_val = cash + float((shares * c_eval).sum())
            if tot_val > 0:
                cash *= (1.0 + rf_daily * (cash / tot_val))

        eq = cash + float((shares * c_eval).sum())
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
    sharpe_excess = float((excess.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0
    sharpe_absolute = float((r_arr.mean() / sd) * np.sqrt(252)) if sd > 0 else 0.0

    peak = np.maximum.accumulate(np.concatenate([[1.0], eq_arr]))[1:]
    drawdowns = eq_arr / peak - 1.0
    max_dd = float(drawdowns.min())

    n_trades = len(tr_df)
    win_trades = tr_df[tr_df['net_return'] > 0] if n_trades else pd.DataFrame()
    loss_trades = tr_df[tr_df['net_return'] < 0] if n_trades else pd.DataFrame()
    win_rate = float(len(win_trades) / n_trades) if n_trades else float("nan")
    pf = float(win_trades['net_return'].sum() / abs(loss_trades['net_return'].sum())) if len(loss_trades) and loss_trades['net_return'].sum() < 0 else float("nan")

    return {
        "config_name": config_name,
        "total_return": tot_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe_excess_rf": sharpe_excess,
        "sharpe_absolute": sharpe_absolute,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "profit_factor": pf,
        "trades_df": tr_df,
        "equity": eq_arr
    }

equity_configs = [
    ("Equities: Config A (Original Baseline)", {"type": "A", "use_model_exit": True}),
    ("Equities: Config B (Break-Even Overlay)", {"type": "B", "use_model_exit": True}),
    # Config C: ATR Initial Stop
    ("Equities: Config C1 (1.5x ATR Initial)", {"type": "C", "multiplier": 1.5, "use_model_exit": True}),
    ("Equities: Config C2 (2.0x ATR Initial)", {"type": "C", "multiplier": 2.0, "use_model_exit": True}),
    ("Equities: Config C3 (2.5x ATR Initial)", {"type": "C", "multiplier": 2.5, "use_model_exit": True}),
    ("Equities: Config C4 (3.0x ATR Initial)", {"type": "C", "multiplier": 3.0, "use_model_exit": True}),
    # Config D: ATR Trailing Stop (Pure Trailing)
    ("Equities: Config D1 (1.5x ATR Trailing)", {"type": "D", "multiplier": 1.5, "use_model_exit": False}),
    ("Equities: Config D2 (2.0x ATR Trailing)", {"type": "D", "multiplier": 2.0, "use_model_exit": False}),
    ("Equities: Config D3 (2.5x ATR Trailing)", {"type": "D", "multiplier": 2.5, "use_model_exit": False}),
    ("Equities: Config D4 (3.0x ATR Trailing)", {"type": "D", "multiplier": 3.0, "use_model_exit": False}),
    # Config E: Combined (2.0x ATR initial -> break-even -> 2.0x ATR trail)
    ("Equities: Config E (Combined ATR Initial + Trailing)", {"type": "E", "initial_multiplier": 2.0, "use_model_exit": True}),
    # Config F: Model EXIT + ATR Trailing Protection
    ("Equities: Config F1 (Model EXIT + 2.0x ATR Trailing)", {"type": "F", "multiplier": 2.0, "trailing": True, "use_model_exit": True}),
    ("Equities: Config F2 (Model EXIT + 2.5x ATR Trailing)", {"type": "F", "multiplier": 2.5, "trailing": True, "use_model_exit": True}),
    ("Equities: Config F3 (Model EXIT + 3.0x ATR Trailing)", {"type": "F", "multiplier": 3.0, "trailing": True, "use_model_exit": True}),
]

equity_results = []
for name, p in equity_configs:
    res_no = simulate_equity_portfolio(name, p, credit_cash_interest=False)
    res_cash = simulate_equity_portfolio(name, p, credit_cash_interest=True)
    equity_results.append({
        "Configuration": name,
        "Total Return": f"{res_no['total_return']*100:.2f}%",
        "CAGR": f"{res_no['cagr']*100:.2f}%",
        "Ann. Vol": f"{res_no['ann_vol']*100:.2f}%",
        "Max DD": f"{res_no['max_drawdown']*100:.2f}%",
        "Trades": res_no['n_trades'],
        "Win Rate": f"{res_no['win_rate']*100:.2f}%",
        "Profit Factor": f"{res_no['profit_factor']:.3f}",
        "Sharpe (rf=6%)": f"{res_no['sharpe_excess_rf']:.3f}",
        "Sharpe (rf=0%)": f"{res_no['sharpe_absolute']:.3f}",
        "Total Ret (+6% Cash)": f"{res_cash['total_return']*100:.2f}%",
        "CAGR (+6% Cash)": f"{res_cash['cagr']*100:.2f}%",
        "Max DD (+6% Cash)": f"{res_cash['max_drawdown']*100:.2f}%",
        "Sharpe (+6% Cash, rf=6%)": f"{res_cash['sharpe_excess_rf']:.3f}",
        "Sharpe (+6% Cash, rf=0%)": f"{res_cash['sharpe_absolute']:.3f}",
    })

df_eq_res = pd.DataFrame(equity_results)
print("\n=== TOP-20 EQUITIES VOLATILITY-ADAPTIVE ABLATION RESULTS ===")
print(df_eq_res[['Configuration', 'Total Return', 'CAGR', 'Max DD', 'Trades', 'Win Rate', 'Profit Factor', 'Total Ret (+6% Cash)']].to_string(index=False))
df_eq_res.to_csv(f"{OUT_DIR}/bluechips_volatility_adaptive_results.csv", index=False)
print(f"\nAll ablation results saved to {OUT_DIR}/")

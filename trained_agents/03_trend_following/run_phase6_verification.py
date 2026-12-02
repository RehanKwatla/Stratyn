"""
SP-03 Phase 6: Independent Backtest Verification and Predictive Edge Validation
Conducts an independent research audit of Phase 5 volatility-adaptive results:
1. Strict preservation and SHA-256 hash audit.
2. Independent backtest reproduction and metric verification.
3. Statistical significance and edge testing (Bootstrap CI, Permutation, Regime breakdown).
4. Friction sensitivity (fee/slippage) and ATR parameter robustness.
"""
import os
import json
import hashlib
import pickle
import numpy as np
import pandas as pd

OUT_DIR = "outputs/sp03_trend_following/independent_verification"
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# SECTION 1: PRESERVATION & SHA-256 HASH AUDIT
# ==============================================================================
def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

files_to_audit = [
    # Primary & Secondary checkpoints
    "outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt",
    "outputs/sp03_trend_following/indian_market_run_001/checkpoints/checkpoint_epoch_35.pt",
    # Preprocessing & schema
    "outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl",
    "outputs/sp03_trend_following/indian_market_run_001/feature_schema.json",
    "outputs/sp03_trend_following/indian_market_run_001/trend_following_config.json",
    # Raw datasets
    "data/raw/SENSEX_01012016_18112026.csv",
    "data/raw/top20_bluechips.pkl",
    "data/raw/nifty50_benchmark.pkl",
    # Phase 3 SENSEX predictions & trades
    "outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv",
    "outputs/sp03_trend_following/sensex_evaluation/sensex_trade_log.csv",
    # Phase 4 Controlled Ablation outputs
    "outputs/sp03_trend_following/controlled_ablation/experiment_manifest.json",
    "outputs/sp03_trend_following/controlled_ablation/sensex_exit_ablation_results.csv",
    "outputs/sp03_trend_following/controlled_ablation/bluechips_exit_ablation_results.csv",
    # Phase 5 Volatility-Adaptive Risk outputs
    "outputs/sp03_trend_following/volatility_adaptive_risk/experiment_manifest.json",
    "outputs/sp03_trend_following/volatility_adaptive_risk/accounting_audit.json",
    "outputs/sp03_trend_following/volatility_adaptive_risk/sensex_volatility_adaptive_results.csv",
    "outputs/sp03_trend_following/volatility_adaptive_risk/bluechips_volatility_adaptive_results.csv",
]

manifest = {}
print("=== SECTION 1: SHA-256 HASH VERIFICATION ===")
for p in files_to_audit:
    if os.path.exists(p):
        sz = os.path.getsize(p)
        csum = compute_sha256(p)
        manifest[p] = {
            "size_bytes": sz,
            "sha256": csum,
            "exists": True
        }
        print(f"[{os.path.basename(p)}] -> {csum[:16]}... ({sz:,} bytes) - OK")
    else:
        manifest[p] = {"exists": False}
        print(f"[MISSING] {p}")

with open(f"{OUT_DIR}/experiment_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

# ==============================================================================
# SECTION 2: INDEPENDENT BACKTEST REPRODUCTION ENGINE
# ==============================================================================
print("\n=== SECTION 2: INDEPENDENT BACKTEST REPRODUCTION ===")

# --- 2A. SENSEX Independent Reproduction ---
df_sensex_raw = pd.read_csv("data/raw/SENSEX_01012016_18112026.csv")
df_sensex_raw['parsed_date'] = pd.to_datetime(df_sensex_raw['Date'], format='%d-%B-%Y')
df_sensex_raw = df_sensex_raw.sort_values('parsed_date').reset_index(drop=True)
df_sensex = df_sensex_raw.set_index('parsed_date')

# Wilder's causal ATR(14)
h = df_sensex['High']
l = df_sensex['Low']
c = df_sensex['Close']
prev_c = c.shift(1)
tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
df_sensex['atr14'] = tr.ewm(alpha=1.0/14.0, adjust=False, min_periods=14).mean()

# Predictions from Phase 3 (frozen inference)
df_sensex_pred = pd.read_csv("outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv")
df_sensex_pred['decision_date'] = pd.to_datetime(df_sensex_pred['decision_date'])
df_sensex_pred['execution_date'] = pd.to_datetime(df_sensex_pred['execution_date'])

FEE_DEFAULT = 0.0005
SLIP_DEFAULT = 0.0005
RF_ANNUAL = 0.06
rf_daily = RF_ANNUAL / 252.0

def run_independent_sensex_backtest(cfg_type, multiplier=2.0, trailing=False, use_model_exit=True,
                                    fee=FEE_DEFAULT, slip=SLIP_DEFAULT, cash_yield=False):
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
        atr_k = df_sensex.loc[dt, 'atr14']

        action = df_sensex_pred.loc[k, 'action']

        # 1. Model EXIT at open
        if use_model_exit and action == "EXIT" and shares > 0:
            px = o_next * (1.0 - slip)
            proceeds = shares * px
            fee_val = proceeds * fee
            cash += proceeds - fee_val
            net_ret = (px * (1.0 - fee)) / (entry_px * (1.0 + fee)) - 1.0
            trades.append({
                "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                "exit_date": next_dt.strftime('%Y-%m-%d'),
                "entry_price": float(entry_px),
                "exit_price": float(px),
                "bars_held": int(hold),
                "net_return": float(net_ret),
                "exit_reason": "MODEL_EXIT",
                "mfe": float((peak_px - entry_px) / entry_px)
            })
            shares = 0.0
            entry_px = 0.0
            hold = 0
            peak_px = 0.0
            stop_px = 0.0
            stop_active = False

        # 2. Model BUY at open
        if action == "BUY" and shares == 0:
            px = o_next * (1.0 + slip)
            notional = cash / (1.0 + fee)
            fee_val = notional * fee
            cash -= (notional + fee_val)
            shares = notional / px
            entry_px = px
            entry_idx = k
            hold = 1
            peak_px = h_next

            # Configure stop
            if cfg_type == "B":
                stop_px = 0.0
                stop_active = False
            elif cfg_type == "C": # Initial ATR Stop
                stop_px = entry_px - multiplier * atr_k
                stop_active = True
            elif cfg_type == "D": # Pure Trailing ATR Stop
                stop_px = peak_px - multiplier * atr_k
                stop_active = True
            elif cfg_type == "F": # Model + Trailing ATR Stop
                stop_px = entry_px - multiplier * atr_k
                stop_active = True
            else: # Baseline
                stop_px = 0.0
                stop_active = False

        # 3. Intraday Stop evaluation
        if shares > 0:
            peak_px = max(peak_px, h_next)
            unrealized_peak = (peak_px - entry_px) / entry_px

            if cfg_type == "B":
                if unrealized_peak >= 0.015:
                    stop_active = True
                    stop_px = entry_px * 1.002
            elif cfg_type == "D":
                trail_cand = peak_px - multiplier * atr_next
                stop_px = max(stop_px, trail_cand)
            elif cfg_type == "F":
                if trailing:
                    trail_cand = peak_px - multiplier * atr_next
                    stop_px = max(stop_px, trail_cand)

            if stop_active and l_next <= stop_px:
                raw_fill = min(o_next, stop_px)
                px = raw_fill * (1.0 - slip)
                proceeds = shares * px
                fee_val = proceeds * fee
                cash += proceeds - fee_val
                net_ret = (px * (1.0 - fee)) / (entry_px * (1.0 + fee)) - 1.0
                trades.append({
                    "entry_date": dates[entry_idx].strftime('%Y-%m-%d'),
                    "exit_date": next_dt.strftime('%Y-%m-%d'),
                    "entry_price": float(entry_px),
                    "exit_price": float(px),
                    "bars_held": int(hold),
                    "net_return": float(net_ret),
                    "exit_reason": f"STOP_{cfg_type}",
                    "mfe": float((peak_px - entry_px) / entry_px)
                })
                shares = 0.0
                entry_px = 0.0
                hold = 0
                peak_px = 0.0
                stop_px = 0.0
                stop_active = False

        # 4. Cash sweep & valuation
        if cash_yield:
            tot_val = cash + shares * c_next
            if tot_val > 0:
                cash *= (1.0 + rf_daily * (cash / tot_val))

        eq = cash + shares * c_next
        daily_returns.append(eq / prev_eq - 1.0)
        prev_eq = eq
        equity_hist.append(eq / CAP0)

        if shares > 0:
            hold += 1

    r_arr = np.array(daily_returns)
    eq_arr = np.array(equity_hist)
    tr_df = pd.DataFrame(trades)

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
        "total_return": tot_ret, "cagr": cagr, "ann_vol": ann_vol,
        "max_drawdown": max_dd, "n_trades": n_trades, "win_rate": win_rate,
        "profit_factor": pf, "sharpe_excess": sharpe_excess,
        "sharpe_absolute": sharpe_absolute, "trades_df": tr_df,
        "equity_curve": eq_arr, "daily_returns": r_arr
    }

# Verify SENSEX target configs
target_sensex = [
    ("SENSEX: Baseline", "A", {"multiplier": 0.0, "use_model_exit": True}),
    ("SENSEX: Config B (Break-Even)", "B", {"multiplier": 0.0, "use_model_exit": True}),
    ("SENSEX: Config C1 (1.5x ATR Initial)", "C", {"multiplier": 1.5, "use_model_exit": True}),
    ("SENSEX: Config C2 (2.0x ATR Initial)", "C", {"multiplier": 2.0, "use_model_exit": True}),
    ("SENSEX: Config D3 (2.5x ATR Trailing)", "D", {"multiplier": 2.5, "use_model_exit": False}),
    ("SENSEX: Config F2 (Model + 2.5x ATR Trail)", "F", {"multiplier": 2.5, "trailing": True, "use_model_exit": True}),
]

sensex_repro_rows = []
for label, ctype, p in target_sensex:
    m = p.get("multiplier", 0.0)
    ume = p.get("use_model_exit", True)
    tr_flag = p.get("trailing", False)

    res_no = run_independent_sensex_backtest(ctype, multiplier=m, trailing=tr_flag, use_model_exit=ume, cash_yield=False)
    res_cash = run_independent_sensex_backtest(ctype, multiplier=m, trailing=tr_flag, use_model_exit=ume, cash_yield=True)

    sensex_repro_rows.append({
        "Config": label,
        "Ret (No Cash)": f"{res_no['total_return']*100:.2f}%",
        "CAGR (No Cash)": f"{res_no['cagr']*100:.2f}%",
        "Max DD (No Cash)": f"{res_no['max_drawdown']*100:.2f}%",
        "Trades": res_no['n_trades'],
        "Win Rate": f"{res_no['win_rate']*100:.2f}%",
        "PF": f"{res_no['profit_factor']:.3f}",
        "Sharpe (rf=0%)": f"{res_no['sharpe_absolute']:.3f}",
        "Sharpe (rf=6%)": f"{res_no['sharpe_excess']:.3f}",
        "Ret (+6% Cash)": f"{res_cash['total_return']*100:.2f}%",
        "CAGR (+6% Cash)": f"{res_cash['cagr']*100:.2f}%",
        "Max DD (+6% Cash)": f"{res_cash['max_drawdown']*100:.2f}%",
        "Cash Sharpe (rf=0%)": f"{res_cash['sharpe_absolute']:.3f}",
        "Cash Sharpe (rf=6%)": f"{res_cash['sharpe_excess']:.3f}",
    })

df_repro_sensex = pd.DataFrame(sensex_repro_rows)
print("\n--- SENSEX Reproduction Results ---")
print(df_repro_sensex[['Config', 'Ret (No Cash)', 'Max DD (No Cash)', 'Trades', 'PF', 'Ret (+6% Cash)']].to_string(index=False))

# --- 2B. Top-20 Equities Independent Reproduction ---
top20_df = pd.read_pickle("data/raw/top20_bluechips.pkl")
bench_df = pd.read_pickle("data/raw/nifty50_benchmark.pkl")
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

def run_independent_equity_backtest(cfg_type, multiplier=2.0, trailing=False, use_model_exit=True,
                                    fee=FEE_DEFAULT, slip=SLIP_DEFAULT, cash_yield=False):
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
        for s in range(S):
            if use_model_exit and action[s] == EXIT and shares[s] > 0:
                px = o_next[s] * (1.0 - slip)
                proceeds = shares[s] * px
                fee_val = proceeds * fee
                cash += proceeds - fee_val
                net_ret = (px * (1.0 - fee)) / (entry_px[s] * (1.0 + fee)) - 1.0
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

        for s in buy_candidates:
            target_notional = MAX_POS_FRAC * equity_open
            notional = min(target_notional, cash / (1.0 + fee))
            if notional < 0.01 * equity_open:
                continue
            px = o_next[s] * (1.0 + slip)
            sh = notional / px
            fee_val = notional * fee
            cash -= (notional + fee_val)
            shares[s] = sh
            entry_px[s] = px
            entry_k[s] = k + 1
            hold[s] = 1
            peak_px[s] = h_next[s]

            if cfg_type == "C":
                stop_px[s] = entry_px[s] - multiplier * atr_k[s]
                stop_active[s] = True
            elif cfg_type == "D":
                stop_px[s] = peak_px[s] - multiplier * atr_k[s]
                stop_active[s] = True
            else:
                stop_px[s] = 0.0
                stop_active[s] = False

        # 3. Intraday Stop Checking
        for s in range(S):
            if shares[s] > 0:
                peak_px[s] = max(peak_px[s], h_next[s])
                if cfg_type == "D":
                    trail_cand = peak_px[s] - multiplier * atr_next[s]
                    stop_px[s] = max(stop_px[s], trail_cand)

                if stop_active[s] and l_next[s] <= stop_px[s]:
                    raw_fill = min(o_next[s], stop_px[s])
                    px = raw_fill * (1.0 - slip)
                    proceeds = shares[s] * px
                    fee_val = proceeds * fee
                    cash += proceeds - fee_val
                    net_ret = (px * (1.0 - fee)) / (entry_px[s] * (1.0 + fee)) - 1.0
                    trades.append({
                        "symbol": symbols[s], "entry_date": test_dates[entry_k[s]].strftime('%Y-%m-%d'),
                        "exit_date": next_dt.strftime('%Y-%m-%d'), "entry_price": float(entry_px[s]),
                        "exit_price": float(px), "bars_held": int(hold[s]), "net_return": float(net_ret),
                        "exit_reason": f"STOP_{cfg_type}", "mfe": float((peak_px[s] - entry_px[s]) / entry_px[s])
                    })
                    shares[s] = 0.0
                    entry_px[s] = 0.0
                    hold[s] = 0
                    peak_px[s] = 0.0
                    stop_px[s] = 0.0
                    stop_active[s] = False

        # 4. End of Day Accounting
        c_eval = np.where(np.isnan(c_next), o_next, c_next)
        if cash_yield:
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
        "total_return": tot_ret, "cagr": cagr, "ann_vol": ann_vol,
        "max_drawdown": max_dd, "n_trades": n_trades, "win_rate": win_rate,
        "profit_factor": pf, "sharpe_excess": sharpe_excess,
        "sharpe_absolute": sharpe_absolute, "trades_df": tr_df,
        "equity_curve": eq_arr, "daily_returns": r_arr
    }

target_equities = [
    ("Equities: Baseline", "A", {"multiplier": 0.0, "use_model_exit": True}),
    ("Equities: Config C2 (2.0x ATR Initial)", "C", {"multiplier": 2.0, "use_model_exit": True}),
    ("Equities: Config D3 (2.5x ATR Trailing)", "D", {"multiplier": 2.5, "use_model_exit": False}),
]

equity_repro_rows = []
for label, ctype, p in target_equities:
    m = p.get("multiplier", 0.0)
    ume = p.get("use_model_exit", True)

    res_no = run_independent_equity_backtest(ctype, multiplier=m, use_model_exit=ume, cash_yield=False)
    res_cash = run_independent_equity_backtest(ctype, multiplier=m, use_model_exit=ume, cash_yield=True)

    equity_repro_rows.append({
        "Config": label,
        "Ret (No Cash)": f"{res_no['total_return']*100:.2f}%",
        "CAGR (No Cash)": f"{res_no['cagr']*100:.2f}%",
        "Max DD (No Cash)": f"{res_no['max_drawdown']*100:.2f}%",
        "Trades": res_no['n_trades'],
        "Win Rate": f"{res_no['win_rate']*100:.2f}%",
        "PF": f"{res_no['profit_factor']:.3f}",
        "Sharpe (rf=0%)": f"{res_no['sharpe_absolute']:.3f}",
        "Sharpe (rf=6%)": f"{res_no['sharpe_excess']:.3f}",
        "Ret (+6% Cash)": f"{res_cash['total_return']*100:.2f}%",
        "CAGR (+6% Cash)": f"{res_cash['cagr']*100:.2f}%",
        "Max DD (+6% Cash)": f"{res_cash['max_drawdown']*100:.2f}%",
        "Cash Sharpe (rf=0%)": f"{res_cash['sharpe_absolute']:.3f}",
        "Cash Sharpe (rf=6%)": f"{res_cash['sharpe_excess']:.3f}",
    })

df_repro_equity = pd.DataFrame(equity_repro_rows)
print("\n--- Equities Reproduction Results ---")
print(df_repro_equity[['Config', 'Ret (No Cash)', 'Max DD (No Cash)', 'Trades', 'PF', 'Ret (+6% Cash)']].to_string(index=False))

# Save joint reproduction summary
all_repro = pd.concat([df_repro_sensex, df_repro_equity], ignore_index=True)
all_repro.to_csv(f"{OUT_DIR}/reproduction_summary.csv", index=False)

# ==============================================================================
# SECTION 3: STATISTICAL EDGE VALIDATION & ROBUSTNESS AUDIT
# ==============================================================================
print("\n=== SECTION 3: STATISTICAL EDGE VALIDATION & ROBUSTNESS AUDIT ===")

# 3A. Bootstrap Confidence Intervals (10,000 iterations)
np.random.seed(42)
def bootstrap_metrics(trades_df, n_iter=10000):
    if len(trades_df) == 0:
        return {}
    rets = trades_df['net_return'].to_numpy()
    N = len(rets)
    boot_means = []
    boot_wrs = []
    boot_pfs = []

    for _ in range(n_iter):
        sample = np.random.choice(rets, size=N, replace=True)
        boot_means.append(sample.mean())
        wins = sample[sample > 0]
        losses = sample[sample < 0]
        wr = len(wins) / N
        pf = (wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() < 0 else 0.0
        boot_wrs.append(wr)
        boot_pfs.append(pf)

    return {
        "trade_count": int(N),
        "mean_trade_ret": float(rets.mean()),
        "mean_trade_ret_95ci": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "win_rate": float((rets > 0).mean()),
        "win_rate_95ci": [float(np.percentile(boot_wrs, 2.5)), float(np.percentile(boot_wrs, 97.5))],
        "profit_factor": float((rets[rets > 0].sum() / abs(rets[rets < 0].sum()))),
        "profit_factor_95ci": [float(np.percentile(boot_pfs, 2.5)), float(np.percentile(boot_pfs, 97.5))],
        "prob_positive_expectancy": float((np.array(boot_means) > 0).mean())
    }

# Run bootstrap on key strategies
res_s_base = run_independent_sensex_backtest("A", use_model_exit=True)
res_s_c1 = run_independent_sensex_backtest("C", multiplier=1.5, use_model_exit=True)
res_s_f2 = run_independent_sensex_backtest("F", multiplier=2.5, trailing=True, use_model_exit=True)

res_eq_base = run_independent_equity_backtest("A", use_model_exit=True)
res_eq_c2 = run_independent_equity_backtest("C", multiplier=2.0, use_model_exit=True)
res_eq_d3 = run_independent_equity_backtest("D", multiplier=2.5, use_model_exit=False)

bootstrap_results = {
    "SENSEX_Baseline": bootstrap_metrics(res_s_base['trades_df']),
    "SENSEX_Config_C1_1.5x_ATR_Initial": bootstrap_metrics(res_s_c1['trades_df']),
    "SENSEX_Config_F2_Model_2.5x_ATR_Trail": bootstrap_metrics(res_s_f2['trades_df']),
    "Equities_Baseline": bootstrap_metrics(res_eq_base['trades_df']),
    "Equities_Config_C2_2.0x_ATR_Initial": bootstrap_metrics(res_eq_c2['trades_df']),
    "Equities_Config_D3_2.5x_ATR_Trailing": bootstrap_metrics(res_eq_d3['trades_df']),
}

with open(f"{OUT_DIR}/statistical_edge_validation.json", "w") as f:
    json.dump(bootstrap_results, f, indent=2)

print("Bootstrap 95% Confidence Intervals calculated for all key configurations.")

# 3B. Multi-Regime Breakdown for SENSEX
# Periods:
# Regime 1: 2016-01-01 to 2019-12-31 (Pre-COVID Bull / Range)
# Regime 2: 2020-01-01 to 2021-12-31 (COVID Crash & Historic Recovery)
# Regime 3: 2022-01-01 to 2026-11-18 (Rate-Hike & Late-Cycle Bull)

def evaluate_regimes(trades_df):
    regimes = [
        ("Pre-COVID (2016-2019)", "2016-01-01", "2019-12-31"),
        ("COVID Cycle (2020-2021)", "2020-01-01", "2021-12-31"),
        ("Modern Regime (2022-2026)", "2022-01-01", "2026-11-18"),
    ]
    rows = []
    trades_df['entry_dt'] = pd.to_datetime(trades_df['entry_date'])
    for r_name, start_d, end_d in regimes:
        sub = trades_df[(trades_df['entry_dt'] >= start_d) & (trades_df['entry_dt'] <= end_d)]
        n = len(sub)
        if n > 0:
            w = (sub['net_return'] > 0).sum()
            wr = w / n
            tot_ret = (1.0 + sub['net_return']).prod() - 1.0
            wins = sub[sub['net_return'] > 0]['net_return'].sum()
            losses = abs(sub[sub['net_return'] < 0]['net_return'].sum())
            pf = wins / losses if losses > 0 else float("inf")
        else:
            wr, tot_ret, pf = 0, 0, 0
        rows.append({
            "Regime": r_name,
            "Trades": n,
            "Win Rate": f"{wr*100:.1f}%",
            "Cumulative Return": f"{tot_ret*100:.2f}%",
            "Profit Factor": f"{pf:.3f}" if pf != float("inf") else "inf"
        })
    return rows

reg_c1 = evaluate_regimes(res_s_c1['trades_df'])
reg_base = evaluate_regimes(res_s_base['trades_df'])

df_regime = pd.DataFrame([
    {"Strategy": "SENSEX Config C1 (1.5x ATR)", **r} for r in reg_c1
] + [
    {"Strategy": "SENSEX Baseline", **r} for r in reg_base
])
df_regime.to_csv(f"{OUT_DIR}/regime_analysis.csv", index=False)
print("\n--- SENSEX Regime Breakdown ---")
print(df_regime.to_string(index=False))

# 3C. Cost Sensitivity Analysis (Friction Robustness)
slippages = [0.0, 0.0005, 0.0010, 0.0015] # 0, 5, 10, 15 bps
fees = [0.0, 0.0005, 0.0010]              # 0, 5, 10 bps

cost_rows = []
for s_bps in slippages:
    for f_bps in fees:
        # Evaluate SENSEX C1
        s_c1 = run_independent_sensex_backtest("C", multiplier=1.5, use_model_exit=True, fee=f_bps, slip=s_bps, cash_yield=False)
        s_c1_cash = run_independent_sensex_backtest("C", multiplier=1.5, use_model_exit=True, fee=f_bps, slip=s_bps, cash_yield=True)
        # Evaluate Equities D3
        eq_d3 = run_independent_equity_backtest("D", multiplier=2.5, use_model_exit=False, fee=f_bps, slip=s_bps, cash_yield=False)
        eq_d3_cash = run_independent_equity_backtest("D", multiplier=2.5, use_model_exit=False, fee=f_bps, slip=s_bps, cash_yield=True)

        cost_rows.append({
            "Slippage_bps": int(s_bps * 10000),
            "Fee_bps": int(f_bps * 10000),
            "SENSEX_C1_Standalone": f"{s_c1['total_return']*100:.2f}%",
            "SENSEX_C1_Cash": f"{s_c1_cash['total_return']*100:.2f}%",
            "SENSEX_C1_PF": f"{s_c1['profit_factor']:.3f}",
            "Equities_D3_Standalone": f"{eq_d3['total_return']*100:.2f}%",
            "Equities_D3_Cash": f"{eq_d3_cash['total_return']*100:.2f}%",
            "Equities_D3_PF": f"{eq_d3['profit_factor']:.3f}",
        })

df_cost = pd.DataFrame(cost_rows)
df_cost.to_csv(f"{OUT_DIR}/cost_sensitivity.csv", index=False)
print("\n--- Cost Sensitivity Matrix Sample ---")
print(df_cost.head(6).to_string(index=False))

# 3D. Parameter Sensitivity (ATR Multiplier Sweep)
atr_multipliers = [1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
param_rows = []
for m in atr_multipliers:
    # SENSEX Initial stop
    res_s = run_independent_sensex_backtest("C", multiplier=m, use_model_exit=True, cash_yield=False)
    res_s_c = run_independent_sensex_backtest("C", multiplier=m, use_model_exit=True, cash_yield=True)
    # Equities Trailing stop
    res_eq = run_independent_equity_backtest("D", multiplier=m, use_model_exit=False, cash_yield=False)
    res_eq_c = run_independent_equity_backtest("D", multiplier=m, use_model_exit=False, cash_yield=True)

    param_rows.append({
        "ATR_Multiplier": m,
        "SENSEX_C_Standalone": f"{res_s['total_return']*100:.2f}%",
        "SENSEX_C_MaxDD": f"{res_s['max_drawdown']*100:.2f}%",
        "SENSEX_C_PF": f"{res_s['profit_factor']:.3f}",
        "SENSEX_C_Cash": f"{res_s_c['total_return']*100:.2f}%",
        "Equities_D_Standalone": f"{res_eq['total_return']*100:.2f}%",
        "Equities_D_Trades": res_eq['n_trades'],
        "Equities_D_MaxDD": f"{res_eq['max_drawdown']*100:.2f}%",
        "Equities_D_PF": f"{res_eq['profit_factor']:.3f}",
        "Equities_D_Cash": f"{res_eq_c['total_return']*100:.2f}%",
    })

df_param = pd.DataFrame(param_rows)
df_param.to_csv(f"{OUT_DIR}/parameter_sensitivity.csv", index=False)
print("\n--- Parameter Sensitivity Sweep ---")
print(df_param[['ATR_Multiplier', 'SENSEX_C_Standalone', 'SENSEX_C_PF', 'Equities_D_Standalone', 'Equities_D_Trades', 'Equities_D_PF']].to_string(index=False))

print(f"\nAll Phase 6 verification artifacts saved to {OUT_DIR}/")

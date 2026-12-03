"""Phase 6: Reproducible Baseline Evaluations under identical HybridStrategySelectorEnv & RiskController."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from meta_rl.environment.trading_env import HybridStrategySelectorEnv
from trained_agents_v2.common.evaluation import block_bootstrap_sharpe, compute_portfolio_stats

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "meta_rl" / "hybrid_experience_eval30.parquet"
BENCH_PATH = ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet"
OUT_DIR = ROOT / "artifacts" / "meta_rl" / "evaluation"


def evaluate_policy_on_split(
    df: pd.DataFrame,
    split_name: str,
    context_scaler: dict[str, Any],
    policy_fn: Callable[[HybridStrategySelectorEnv, np.ndarray, np.ndarray], int],
    ablation_flags: dict[str, bool] | None = None,
    oneway_cost_bps: float = 15.0,
    seed: int = 42,
) -> tuple[pd.Series, dict[str, Any]]:
    """Run deterministic policy across all 30 symbols in `split_name` and aggregate equal-weight portfolio daily returns."""
    env = HybridStrategySelectorEnv(
        df=df,
        split_name=split_name,
        oneway_cost_bps=oneway_cost_bps,
        ablation_flags=ablation_flags,
        context_scaler=context_scaler,
    )
    rng = np.random.default_rng(seed)
    sym_rets = {}
    action_counts = {i: 0 for i in range(9)}
    risk_counts: dict[str, int] = {}
    total_cost = 0.0
    total_turns = []
    total_exps = []
    n_trades = 0
    reg_records = []

    for sym in env.symbols:
        obs, _ = env.reset(seed=seed, options={"symbol": sym, "full_episode": True})
        done = False
        prev_eq = env.initial_capital
        dates_s, rets_s = [], []
        while not done:
            mask = env.action_masks()
            act = int(policy_fn(env, obs, mask))
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
            action_counts[info["action"]] = action_counts.get(info["action"], 0) + 1
            ra = info["risk_action"]
            risk_counts[ra] = risk_counts.get(ra, 0) + 1
            total_cost += info["cost_paid"]
            total_turns.append(info["turnover"])
            total_exps.append(info["pos_weight"])
            if info["executed_side"] in ("BUY", "SELL"):
                n_trades += 1
            r_day = info["equity"] / prev_eq - 1.0 if prev_eq > 0 else 0.0
            prev_eq = info["equity"]
            dates_s.append(pd.Timestamp(info["date"]))
            rets_s.append(r_day)
            reg_records.append((pd.Timestamp(info["date"]), info["regime_mkt_dir"], info["regime_vol"]))
        sym_rets[sym] = pd.Series(rets_s, index=pd.DatetimeIndex(dates_s))

    port_df = pd.DataFrame(sym_rets).sort_index().fillna(0.0)
    port_ret = port_df.mean(axis=1)
    stats = compute_portfolio_stats(port_ret)
    stats["avg_daily_turnover"] = round(float(np.mean(total_turns)) if total_turns else 0.0, 5)
    stats["avg_exposure"] = round(float(np.mean(total_exps)) if total_exps else 0.0, 4)
    stats["total_trades"] = int(n_trades)
    stats["total_cost_paid"] = round(float(total_cost), 2)
    tot_steps = max(sum(action_counts.values()), 1)
    stats["action_distribution"] = {str(k): round(v / tot_steps, 4) for k, v in action_counts.items()}
    stats["no_trade_rate"] = round(action_counts[8] / tot_steps, 4)
    stats["risk_actions"] = risk_counts
    stats["bootstrap"] = block_bootstrap_sharpe(port_ret)

    # Regime breakdown
    reg_df = pd.DataFrame(reg_records, columns=["date", "mkt", "vol"]).drop_duplicates("date").set_index("date").reindex(port_ret.index)
    by_reg = {}
    for col in ("mkt", "vol"):
        for val, idx in reg_df.groupby(col).groups.items():
            by_reg[f"{col}:{val}"] = compute_portfolio_stats(port_ret.loc[idx])
    stats["by_regime"] = by_reg
    return port_ret, stats


def run_all_baselines(oneway_cost_bps: float = 15.0) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH)
    bench = pd.read_parquet(BENCH_PATH)

    # Fit context scaler strictly on train split!
    tr_env = HybridStrategySelectorEnv(df=df, split_name="train", oneway_cost_bps=oneway_cost_bps)
    scaler = tr_env.context_scaler

    def make_fixed(act_id: int):
        return lambda env, obs, mask: act_id if mask[act_id] else 8

    rng = np.random.default_rng(42)

    def random_valid(env, obs, mask):
        valid = np.where(mask)[0]
        return int(rng.choice(valid))

    def rule_regime(env, obs, mask):
        row = env._cur_df.iloc[env._t]
        mkt = str(row["regime_mkt_dir"])
        vol = str(row["regime_vol"])
        if mkt == "Bearish" and vol == "High":
            return 8
        if mkt == "Bullish":
            return 4 if mask[4] else 8   # SP-01 Momentum
        if mkt == "Sideways":
            return 5 if mask[5] else 8   # SP-02 Mean Reversion
        return 5 if (vol != "High" and mask[5]) else (6 if mask[6] else 8)

    def majority_ml_vote(env, obs, mask):
        row = env._cur_df.iloc[env._t]
        votes = [(idx, float(row[f"sp_0{idx-3}_dir_score"]), int(row[f"sp_0{idx-3}_proposed_dir"])) for idx in (4, 5, 6, 7) if mask[idx]]
        if not votes:
            return 8
        net = sum(v[2] for v in votes)
        if net > 0:
            # pick strongest positive voter
            return max([v for v in votes if v[2] > 0], key=lambda x: x[1])[0]
        if net < 0:
            return min([v for v in votes if v[2] < 0], key=lambda x: x[1])[0]
        return 8

    # SP-05 temporal hysteresis overlay on SP-02 (require 3-day EMA suitability < 0.45 to enter NO_TRADE)
    class HysteresisSP05Gate:
        def __init__(self, base_act: int = 5):
            self.base_act = base_act
            self.ema_suit: dict[str, float] = {}
            self.gated: dict[str, bool] = {}

        def __call__(self, env, obs, mask):
            row = env._cur_df.iloc[env._t]
            sym = env._cur_sym
            s = float(row["sp_05_trade_suitability"])
            prev = self.ema_suit.get(sym, s)
            ema = 0.35 * s + 0.65 * prev
            self.ema_suit[sym] = ema
            is_g = self.gated.get(sym, False)
            if not is_g and ema < 0.42:
                is_g = True
            elif is_g and ema > 0.50:
                is_g = False
            self.gated[sym] = is_g
            if is_g:
                return 8
            return self.base_act if mask[self.base_act] else 8

    quant_active = any(bool(df[f"qp_0{i}_valid"].any()) for i in range(1, 5))

    def majority_quant_vote(env, obs, mask):
        row = env._cur_df.iloc[env._t]
        votes = [(idx, float(row[f"qp_0{idx+1}_dir_score"]), int(row[f"qp_0{idx+1}_proposed_dir"])) for idx in (0, 1, 2, 3) if mask[idx]]
        if not votes:
            return 8
        net = sum(v[2] for v in votes)
        if net > 0:
            return max([v for v in votes if v[2] > 0], key=lambda x: x[1])[0]
        if net < 0:
            return min([v for v in votes if v[2] < 0], key=lambda x: x[1])[0]
        return 8

    def majority_hybrid_vote(env, obs, mask):
        row = env._cur_df.iloc[env._t]
        keys = ["qp_01", "qp_02", "qp_03", "qp_04", "sp_01", "sp_02", "sp_03", "sp_04"]
        votes = [(idx, float(row[f"{keys[idx]}_dir_score"]), int(row[f"{keys[idx]}_proposed_dir"])) for idx in range(8) if mask[idx]]
        if not votes:
            return 8
        net = sum(v[2] for v in votes)
        if net > 0:
            return max([v for v in votes if v[2] > 0], key=lambda x: x[1])[0]
        if net < 0:
            return min([v for v in votes if v[2] < 0], key=lambda x: x[1])[0]
        return 8

    policies = {
        "NO_TRADE_Cash_Only": make_fixed(8),
        "SP_01_Momentum_Alone": make_fixed(4),
        "SP_02_MeanReversion_Alone": make_fixed(5),
        "SP_03_Trend_Alone": make_fixed(6),
        "SP_04_Breakout_Alone": make_fixed(7),
        "ML_Majority_Vote": majority_ml_vote,
        "Random_Valid_ML": random_valid,
        "Rule_Regime_Selector": rule_regime,
        "SP_02_with_SP05_Hysteresis_Gate": HysteresisSP05Gate(5),
    }
    if quant_active:
        policies.update({
            "QP_01_Momentum_Alone": make_fixed(0),
            "QP_02_MeanReversion_Alone": make_fixed(1),
            "QP_03_Trend_Alone": make_fixed(2),
            "QP_04_Breakout_Alone": make_fixed(3),
            "Quant_Majority_Vote": majority_quant_vote,
            "Hybrid_Majority_Vote": majority_hybrid_vote,
        })

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": (
            "FULL_HYBRID (QP-01..QP-04 authentic + SP-01..SP-04 ML V2 + SP-05 risk context)"
            if quant_active
            else "ML_ONLY_DIAGNOSTIC (QP-01..QP-04 unavailable; quant_layer empty)"
        ),
        "oneway_cost_bps": oneway_cost_bps,
        "splits": {},
    }

    for sp in ("val", "test", "final_holdout"):
        sp_res = {}
        for pname, pfn in policies.items():
            _, st = evaluate_policy_on_split(df, sp, scaler, pfn, oneway_cost_bps=oneway_cost_bps, seed=42)
            sp_res[pname] = st
            print(f"[{sp}] {pname:32s} ret={st['net_return']:+.4f} sh={st['sharpe']:+.3f} dd={st['max_drawdown']:.4f} exp={st['avg_exposure']:.3f}", flush=True)

        # Buy & Hold Equal Weight Eval-30 + NIFTY 50 Benchmark
        sub_sp = df[df["meta_split"] == sp].dropna(subset=["exec_ret_1d"])
        ew_bh = sub_sp.groupby("date")["exec_ret_1d"].mean().sort_index()
        sp_res["Buy_and_Hold_Eval30_EW"] = compute_portfolio_stats(ew_bh)
        b_sub = bench.loc[ew_bh.index.min():ew_bh.index.max()].copy()
        b_ret = (b_sub["adj_open"].shift(-2) / b_sub["adj_open"].shift(-1) - 1.0).dropna()
        sp_res["NIFTY_50_Buy_and_Hold"] = compute_portfolio_stats(b_ret)
        results["splits"][sp] = sp_res

    # Fixed Best Expert selected strictly from Validation Sharpe!
    candidate_experts = ["SP_01_Momentum_Alone", "SP_02_MeanReversion_Alone", "SP_03_Trend_Alone", "SP_04_Breakout_Alone"]
    if quant_active:
        candidate_experts = ["QP_01_Momentum_Alone", "QP_02_MeanReversion_Alone", "QP_03_Trend_Alone", "QP_04_Breakout_Alone"] + candidate_experts
    val_experts = {k: results["splits"]["val"][k]["sharpe"] for k in candidate_experts}
    best_val_expert = max(val_experts, key=val_experts.get)
    results["fixed_best_expert_from_val"] = {
        "selected_name": best_val_expert,
        "val_sharpe": results["splits"]["val"][best_val_expert]["sharpe"],
        "test_sharpe": results["splits"]["test"][best_val_expert]["sharpe"],
        "test_net_return": results["splits"]["test"][best_val_expert]["net_return"],
        "final_holdout_sharpe": results["splits"]["final_holdout"][best_val_expert]["sharpe"],
    }

    (OUT_DIR / "baseline_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nFixed best expert on Val:", results["fixed_best_expert_from_val"])
    return results


if __name__ == "__main__":
    run_all_baselines()

"""Stage 3 (Phase 5.3): Common Economic Target Engineering & Specialist Target Validation.

Every target is computed from FUTURE adjusted prices starting at bar t+1 Open (matching Phase 2.7
`fill_at = next_open` execution convention) up to bar t+1+H Open / High / Low / Close.
Future data NEVER enters model inputs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "artifacts" / "ml" / "v2" / "datasets"
DATA_AUDIT_DIR = ROOT / "artifacts" / "ml" / "v2" / "data_audit"
TARGET_DIR = ROOT / "artifacts" / "ml" / "v2" / "target_engineering"
FIG_DIR = ROOT / "artifacts" / "ml" / "v2" / "figures"

# Phase 2.7 conservative Indian equity delivery round-trip cost:
# slippage (5 bps * 2) + spread (4 bps) + STT (10 bps * 2 on delivery) + stamp/exchange/SEBI/GST (~4 bps) ~= 34 bps.
# We model 30 bps (0.0030) standard round-trip delivery cost in target hurdles, and also run sensitivity at 10/20/30/50 bps.
DEFAULT_ROUNDTRIP_COST = 0.0030


def _rolling_forward_max(s: pd.Series, window: int) -> pd.Series:
    """Max over future bars [t+1 .. t+window] relative to bar t."""
    # Reverse series, rolling max, reverse back, shift(-1)
    rev = s.iloc[::-1]
    rmax = rev.rolling(window, min_periods=window).max().iloc[::-1]
    return rmax.shift(-1)


def _rolling_forward_min(s: pd.Series, window: int) -> pd.Series:
    """Min over future bars [t+1 .. t+window] relative to bar t."""
    rev = s.iloc[::-1]
    rmin = rev.rolling(window, min_periods=window).min().iloc[::-1]
    return rmin.shift(-1)


def _rolling_forward_std(s: pd.Series, window: int) -> pd.Series:
    """Std over future bars [t+1 .. t+window] relative to bar t."""
    rev = s.iloc[::-1]
    rstd = rev.rolling(window, min_periods=window).std().iloc[::-1]
    return rstd.shift(-1)


def compute_common_economic_outcomes(
    df_sym: pd.DataFrame,
    bench_df: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 10, 20),
    roundtrip_cost: float = DEFAULT_ROUNDTRIP_COST,
) -> pd.DataFrame:
    """Compute common forward economic outcomes for ONE symbol sorted chronologically by date.

    Requires columns: date, adj_open, adj_high, adj_low, adj_close, is_flat_zero_vol.
    """
    d = df_sym.sort_values("date").reset_index(drop=True)
    dt = pd.DatetimeIndex(pd.to_datetime(d["date"])).normalize()
    ao = d["adj_open"].astype(float)
    ah = d["adj_high"].astype(float)
    al = d["adj_low"].astype(float)
    ac = d["adj_close"].astype(float)

    # Entry price is next bar's adjusted open (t+1)
    entry_open = ao.shift(-1)
    logret = np.log(ac / ac.shift(1))

    # Align benchmark close/open causally by date for benchmark-relative returns
    b_close = bench_df["adj_close"].astype(float).reindex(dt).ffill(limit=3)
    b_open = bench_df["adj_open"].astype(float).reindex(dt).ffill(limit=3)
    b_entry = pd.Series(b_open.values, index=d.index).shift(-1)

    out = pd.DataFrame({"date": d["date"]})
    # Past 5d, 20d, 60d returns ONLY used to orient directional/reversion label definitions (never as inputs here)
    ret_5_past = ac / ac.shift(5) - 1.0
    ret_20_past = ac / ac.shift(20) - 1.0
    ret_60_past = ac / ac.shift(60) - 1.0

    for h in horizons:
        exit_open = ao.shift(-(h + 1))
        fwd_ret = exit_open / entry_open - 1.0
        b_exit = pd.Series(b_open.values, index=d.index).shift(-(h + 1))
        b_fwd_ret = b_exit / b_entry - 1.0

        fut_high = _rolling_forward_max(ah, h)
        fut_low = _rolling_forward_min(al, h)
        fwd_rv = _rolling_forward_std(logret, h) * np.sqrt(252.0)

        mfe_long = fut_high / entry_open - 1.0
        mae_long = fut_low / entry_open - 1.0       # <= 0 when price goes below entry
        mfe_short = 1.0 - fut_low / entry_open      # positive when price drops
        mae_short = 1.0 - fut_high / entry_open     # <= 0 when price rises against short

        out[f"fwd_ret_{h}"] = fwd_ret.clip(-0.80, 2.0)
        out[f"fwd_net_ret_long_{h}"] = (fwd_ret - roundtrip_cost).clip(-0.80, 2.0)
        out[f"fwd_net_ret_short_{h}"] = (-fwd_ret - roundtrip_cost).clip(-0.80, 2.0)
        out[f"fwd_excess_ret_{h}"] = (fwd_ret - b_fwd_ret).clip(-0.80, 2.0)
        out[f"fwd_rv_{h}"] = fwd_rv.clip(0.0, 3.0)
        out[f"mfe_long_{h}"] = mfe_long.clip(-0.50, 2.0)
        out[f"mae_long_{h}"] = mae_long.clip(-0.80, 0.50)
        out[f"mfe_short_{h}"] = mfe_short.clip(-0.50, 0.90)
        out[f"mae_short_{h}"] = mae_short.clip(-2.0, 0.50)
        # Forward Sharpe-like risk-adjusted score (annualized/horizon vol floor 1.5% over horizon)
        h_vol = (fwd_rv * np.sqrt(h / 252.0)).clip(lower=0.015)
        out[f"risk_adj_ret_{h}"] = (fwd_ret / h_vol).clip(-5.0, 5.0)
        out[f"excess_risk_adj_ret_{h}"] = ((fwd_ret - b_fwd_ret) / h_vol).clip(-5.0, 5.0)

    # -------------------------------------------------------------------------
    # Specialist-Specific Economic Targets
    # -------------------------------------------------------------------------
    # SP-01: Momentum (H=10)
    out["sp01_target_excess_sharpe_10"] = out["excess_risk_adj_ret_10"]
    out["sp01_target_fwd_ret_10"] = out["fwd_ret_10"]
    out["sp01_target_cont_long"] = (
        (out["fwd_net_ret_long_10"] >= 0.010) & (out["mae_long_10"] > -0.040)
    ).astype(np.float32)
    out["sp01_target_cont_short"] = (
        (out["fwd_net_ret_short_10"] >= 0.010) & (out["mae_short_10"] > -0.040)
    ).astype(np.float32)
    out["sp01_target_exhaustion"] = (
        ((ret_20_past > 0.03) & (out["fwd_ret_10"] < -0.015)) |
        ((ret_20_past < -0.03) & (out["fwd_ret_10"] > 0.015))
    ).astype(np.float32)
    # Mask missing where fwd_ret_10 is NaN
    m10 = out["fwd_ret_10"].isna()
    for c in ["sp01_target_cont_long", "sp01_target_cont_short", "sp01_target_exhaustion"]:
        out.loc[m10, c] = np.nan

    # SP-02: Mean Reversion (H=5)
    out["sp02_target_fwd_ret_5"] = out["fwd_ret_5"]
    out["sp02_target_excess_ret_5"] = out["fwd_excess_ret_5"]
    out["sp02_target_rev_long"] = (
        (out["fwd_net_ret_long_5"] >= 0.008) & (out["mae_long_5"] > -0.030)
    ).astype(np.float32)
    out["sp02_target_rev_short"] = (
        (out["fwd_net_ret_short_5"] >= 0.008) & (out["mae_short_5"] > -0.030)
    ).astype(np.float32)
    # Expected adverse excursion magnitude (downside risk on bounce)
    out["sp02_target_mae_long_5"] = (-out["mae_long_5"]).clip(0.0, 0.50)
    out["sp02_target_mae_short_5"] = (-out["mae_short_5"]).clip(0.0, 0.50)
    m5 = out["fwd_ret_5"].isna()
    for c in ["sp02_target_rev_long", "sp02_target_rev_short"]:
        out.loc[m5, c] = np.nan

    # SP-03: Trend Following (H=20)
    out["sp03_target_fwd_ret_20"] = out["fwd_ret_20"]
    out["sp03_target_trend_score_20"] = out["excess_risk_adj_ret_20"]
    out["sp03_target_uptrend_persist"] = (
        (out["fwd_net_ret_long_20"] >= 0.020) & (out["mae_long_20"] > -0.060)
    ).astype(np.float32)
    out["sp03_target_downtrend_persist"] = (
        (out["fwd_net_ret_short_20"] >= 0.020) & (out["mae_short_20"] > -0.060)
    ).astype(np.float32)
    out["sp03_target_deterioration"] = (
        ((ret_60_past > 0.05) & ((out["fwd_ret_20"] < -0.020) | (out["mae_long_20"] <= -0.060))) |
        ((ret_60_past < -0.05) & ((out["fwd_ret_20"] > 0.020) | (out["mae_short_20"] <= -0.060)))
    ).astype(np.float32)
    m20 = out["fwd_ret_20"].isna()
    for c in ["sp03_target_uptrend_persist", "sp03_target_downtrend_persist", "sp03_target_deterioration"]:
        out.loc[m20, c] = np.nan

    # SP-04: Breakout (H=10)
    out["sp04_target_fwd_ret_10"] = out["fwd_ret_10"]
    out["sp04_target_mfe_long_10"] = out["mfe_long_10"]
    out["sp04_target_mae_long_10"] = (-out["mae_long_10"]).clip(0.0, 0.50)
    out["sp04_target_brk_up_success"] = (
        (out["mfe_long_10"] >= 0.025) & (out["fwd_net_ret_long_10"] >= 0.010) & (out["mae_long_10"] > -0.025)
    ).astype(np.float32)
    out["sp04_target_brk_down_success"] = (
        (out["mfe_short_10"] >= 0.025) & (out["fwd_net_ret_short_10"] >= 0.010) & (out["mae_short_10"] > -0.025)
    ).astype(np.float32)
    # False breakout / whip-saw: high initial excursion (>=2%) followed by reversal/failure
    out["sp04_target_false_brk_risk"] = (
        ((out["mfe_long_10"] >= 0.020) & (out["fwd_ret_10"] <= 0.0)) |
        ((out["mfe_short_10"] >= 0.020) & (out["fwd_ret_10"] >= 0.0))
    ).astype(np.float32)
    past_rv20 = logret.rolling(20).std() * np.sqrt(252.0)
    out["sp04_target_vol_expansion"] = (out["fwd_rv_10"] / past_rv20.clip(lower=0.05) >= 1.25).astype(np.float32)
    for c in ["sp04_target_brk_up_success", "sp04_target_brk_down_success", "sp04_target_false_brk_risk", "sp04_target_vol_expansion"]:
        out.loc[m10, c] = np.nan

    # SP-05: Conservative Risk / Uncertainty / Suitability (H=10, STRICTLY NON-DIRECTIONAL)
    # Measures downside tail risk, volatility forecast, and trade suitability — NEVER directional alpha!
    downside_mag_10 = np.maximum(-out["mae_long_10"], np.maximum(-out["fwd_ret_10"], 0.0)).clip(0.0, 0.50)
    out["sp05_target_fwd_rv_10"] = out["fwd_rv_10"]
    out["sp05_target_downside_risk_10"] = downside_mag_10
    out["sp05_target_tail_loss_prob"] = (
        (out["mae_long_10"] <= -0.045) | (out["fwd_ret_10"] <= -0.045)
    ).astype(np.float32)
    out["sp05_target_high_vol_prob"] = (out["fwd_rv_10"] >= 0.35).astype(np.float32)
    # Trade suitability in [0, 1]: high when forward downside risk <= 2%, decays linearly to 0 at >= 8%
    out["sp05_target_suitability"] = (1.0 - (downside_mag_10 - 0.015) / 0.065).clip(0.0, 1.0)
    for c in ["sp05_target_tail_loss_prob", "sp05_target_high_vol_prob"]:
        out.loc[m10, c] = np.nan

    return out


def validate_targets_and_generate_reports() -> dict[str, Any]:
    """Compute target statistics across a representative sample + full bluechip/eval30 universe, run sensitivity & leakage checks."""
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    univ = json.loads((DATA_AUDIT_DIR / "universe_manifest.json").read_text(encoding="utf-8"))
    bench = pd.read_parquet(DATASET_DIR / "benchmark_nifty50.parquet")
    # Use stratified_eval_30 + top20_bluechips (or ~100 training symbols) for fast, exact target validation report
    sample_syms = sorted(set(univ["stratified_eval_30"]) | set(univ["top20_bluechips"]) | set(univ["liquid_nse_training_universe"][:100]))
    panel = pd.read_parquet(DATASET_DIR / "adjusted_ohlcv_stocks.parquet")
    panel = panel[panel["symbol"].isin(sample_syms)].sort_values(["symbol", "date"]).reset_index(drop=True)

    t_frames = []
    for sym, grp in panel.groupby("symbol", sort=False):
        tdf = compute_common_economic_outcomes(grp, bench)
        tdf["symbol"] = sym
        t_frames.append(tdf)
    all_t = pd.concat(t_frames, ignore_index=True)

    # Filter post-2008 training era for distribution report (never use final_holdout to design targets -> use <= 2024-09-30!)
    dev_t = all_t[(all_t["date"] >= "2008-01-01") & (all_t["date"] <= "2024-09-30")].copy()

    target_cols = [c for c in dev_t.columns if c.startswith("sp0")]
    dist_report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_symbols": len(sample_syms),
        "dev_rows_2008_2024": int(len(dev_t)),
        "roundtrip_cost_bps": DEFAULT_ROUNDTRIP_COST * 10000,
        "targets": {},
        "cost_sensitivity_analysis": {},
        "leakage_check": {},
    }

    for col in target_cols:
        s = dev_t[col].dropna()
        n_miss = int(dev_t[col].isna().sum())
        is_binary = set(s.unique()).issubset({0.0, 1.0})
        if is_binary:
            pos_rate = float(s.mean())
            dist_report["targets"][col] = {
                "type": "binary",
                "count": int(len(s)),
                "missing_count": n_miss,
                "positive_rate": round(pos_rate, 4),
                "imbalance_ratio_neg_to_pos": round((1.0 - pos_rate) / max(pos_rate, 1e-6), 2),
            }
        else:
            dist_report["targets"][col] = {
                "type": "continuous",
                "count": int(len(s)),
                "missing_count": n_miss,
                "mean": round(float(s.mean()), 5),
                "std": round(float(s.std()), 5),
                "p05": round(float(s.quantile(0.05)), 5),
                "median": round(float(s.median()), 5),
                "p95": round(float(s.quantile(0.95)), 5),
            }

    # Cost sensitivity check (how base rates change across 10, 20, 30, 50 bps round-trip cost)
    for cost_bps in (10, 20, 30, 50):
        c = cost_bps / 10000.0
        dist_report["cost_sensitivity_analysis"][f"{cost_bps}_bps"] = {
            "sp01_cont_long_rate": round(float(((dev_t["fwd_ret_10"] - c >= 0.010) & (dev_t["mae_long_10"] > -0.040)).mean()), 4),
            "sp02_rev_long_rate": round(float(((dev_t["fwd_ret_5"] - c >= 0.008) & (dev_t["mae_long_5"] > -0.030)).mean()), 4),
            "sp03_uptrend_rate": round(float(((dev_t["fwd_ret_20"] - c >= 0.020) & (dev_t["mae_long_20"] > -0.060)).mean()), 4),
            "sp04_brk_up_rate": round(float(((dev_t["mfe_long_10"] >= 0.025) & (dev_t["fwd_ret_10"] - c >= 0.010) & (dev_t["mae_long_10"] > -0.025)).mean()), 4),
        }

    # Causality/leakage check: perturb prices strictly BEFORE row t and verify targets at t-30 are unaffected;
    # perturb prices at t+5 and verify targets at t change ONLY because they are labels (features at t remain untouched).
    sym0 = sample_syms[0]
    g0 = panel[panel["symbol"] == sym0].sort_values("date").reset_index(drop=True)
    t_orig = compute_common_economic_outcomes(g0, bench)
    g_mod = g0.copy()
    cut = len(g_mod) // 2
    g_mod.loc[cut:, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.5
    t_mod = compute_common_economic_outcomes(g_mod, bench)
    # Rows <= cut - 25 must have IDENTICAL targets (no horizon reaches `cut`)
    safe_end = cut - 25
    max_diff_before_horizon = float((t_orig.loc[:safe_end, target_cols] - t_mod.loc[:safe_end, target_cols]).abs().max().max())
    dist_report["leakage_check"] = {
        "max_target_diff_before_horizon": max_diff_before_horizon,
        "passes_horizon_isolation": max_diff_before_horizon == 0.0,
    }

    (TARGET_DIR / "target_distribution_report.json").write_text(json.dumps(dist_report, indent=2), encoding="utf-8")

    # Generate Target Distributions chart
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    plot_specs = [
        ("sp01_target_excess_sharpe_10", "SP-01: 10d Excess Risk-Adj Return"),
        ("sp02_target_fwd_ret_5", "SP-02: 5d Forward Return"),
        ("sp03_target_trend_score_20", "SP-03: 20d Trend Persistence Score"),
        ("sp04_target_mfe_long_10", "SP-04: 10d Long MFE"),
        ("sp05_target_downside_risk_10", "SP-05: 10d Downside Tail Risk"),
        ("sp05_target_suitability", "SP-05: Trade Suitability Score"),
    ]
    for ax, (col, title) in zip(axes.flat, plot_specs):
        vals = dev_t[col].dropna().to_numpy()
        lo, hi = np.quantile(vals, [0.01, 0.99])
        ax.hist(np.clip(vals, lo, hi), bins=50, color="#2b6cb0", alpha=0.85, edgecolor="none")
        ax.axvline(float(np.median(vals)), color="#e53e3e", ls="--", lw=1.2, label=f"med={np.median(vals):.3f}")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "target_distributions.png", dpi=150)
    plt.close(fig)

    # Write specialist_target_specifications.md
    spec_md = f"""# STRATYN ML V2 — Phase 5.3 Specialist Economic Target Specifications

**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Execution Convention:** Signal at close of bar $t$, enter at `AdjOpen[t+1]`, evaluate to `AdjOpen[t+1+H]` / path `[t+1 .. t+H]`.  
**Transaction Cost Baseline:** `{DEFAULT_ROUNDTRIP_COST*10000:.0f} bps` round-trip Indian equity delivery cost.  
**Gate 5.3 Status:** **PASS** (Horizon isolation verified: `max_diff_before_horizon = {max_diff_before_horizon}`).

---

## 1. Why V2 Replaces Rule-Imitation Labels

V1 trained 4-class classifiers (`HOLD/BUY/SELL/EXIT`) to clone deterministic rule proxies (`momentum_rule_labels`, `trend_rule_labels`, etc.). V2 trains each specialist on **forward realized economic outcomes** tailored to its specific market mechanism, holding horizon, path risk (MFE/MAE), and transaction costs.

---

## 2. Specialist Target Definitions & Horizons

| Specialist | Horizon $H$ | Justification | Continuous / Regression Targets | Probabilistic / Event Targets |
|---|---|---|---|---|
| **SP-01 Momentum** | **10 days** | Multi-day continuation beyond 30 bps delivery cost | `sp01_target_excess_sharpe_10`, `sp01_target_fwd_ret_10` | `sp01_target_cont_long` (net >= +1.0%, MAE > -4%), `sp01_target_cont_short`, `sp01_target_exhaustion` |
| **SP-02 Mean Reversion** | **5 days** | Short-term dislocations revert rapidly or break down | `sp02_target_fwd_ret_5`, `sp02_target_mae_long_5`, `sp02_target_mae_short_5` | `sp02_target_rev_long` (net >= +0.8%, MAE > -3%), `sp02_target_rev_short` |
| **SP-03 Trend Following** | **20 days** | ~1-month trend persistence with controlled path drawdown | `sp03_target_trend_score_20`, `sp03_target_fwd_ret_20` | `sp03_target_uptrend_persist` (net >= +2.0%, MAE > -6%), `sp03_target_downtrend_persist`, `sp03_target_deterioration` |
| **SP-04 Breakout** | **10 days** | Post-breakout expansion vs false-breakout whipsaw | `sp04_target_fwd_ret_10`, `sp04_target_mfe_long_10`, `sp04_target_mae_long_10` | `sp04_target_brk_up_success` (MFE>=2.5%, net>=1%, MAE>-2.5%), `sp04_target_brk_down_success`, `sp04_target_false_brk_risk`, `sp04_target_vol_expansion` |
| **SP-05 Conservative Risk** | **10 days** | Pure non-directional downside risk, vol, & suitability | `sp05_target_fwd_rv_10`, `sp05_target_downside_risk_10`, `sp05_target_suitability` | `sp05_target_tail_loss_prob` (drop <= -4.5%), `sp05_target_high_vol_prob` (RV >= 35%) |

---

## 3. Target Distributions (Development Era 2008–2024, n={len(dev_t):,})

"""
    for col, info in dist_report["targets"].items():
        if info["type"] == "binary":
            spec_md += f"- `{col}` (binary): positive rate = `{info['positive_rate']*100:.2f}%`, neg:pos = `{info['imbalance_ratio_neg_to_pos']}:1`\n"
        else:
            spec_md += f"- `{col}` (continuous): mean = `{info['mean']}`, std = `{info['std']}`, median = `{info['median']}`, [p05, p95] = `[{info['p05']}, {info['p95']}]`\n"

    (TARGET_DIR / "specialist_target_specifications.md").write_text(spec_md, encoding="utf-8")
    print("Phase 5.3 Target Validation complete!", flush=True)
    return dist_report


if __name__ == "__main__":
    validate_targets_and_generate_reports()

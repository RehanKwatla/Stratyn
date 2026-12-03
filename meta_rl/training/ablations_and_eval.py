"""Phase 8, 9, 10: Controlled Validation Ablations, Configuration Freeze & Untouched Test Evaluation."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO

from meta_rl.environment.reward_function import RewardConfig
from meta_rl.training.baselines import evaluate_policy_on_split
from meta_rl.training.train_ppo import train_single_ppo_run

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "meta_rl" / "hybrid_experience_eval30.parquet"
ART_DIR = ROOT / "artifacts" / "meta_rl"
FINAL_MODEL_DIR = ROOT / "meta_rl" / "models" / "final"


def run_ablations_and_final_evaluation() -> dict[str, Any]:
    (ART_DIR / "ablation").mkdir(parents=True, exist_ok=True)
    (ART_DIR / "evaluation").mkdir(parents=True, exist_ok=True)
    (ART_DIR / "configs").mkdir(parents=True, exist_ok=True)
    (ART_DIR / "plots").mkdir(parents=True, exist_ok=True)
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    train_sum = json.loads((ART_DIR / "training_logs" / "ppo_training_summary.json").read_text(encoding="utf-8"))
    hp = train_sum["selected_hyperparams"]

    quant_active = any(bool(df[f"qp_0{i}_valid"].any()) for i in range(1, 5))

    # 1. Controlled Validation Ablation Suite (seed=42, 60k timesteps on Validation ONLY)
    ablation_specs = {
        "abl_without_sp05": ({"include_quant": True, "include_ml": True, "include_sp05": False, "include_regime": True, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, False, None),
        "abl_without_regime": ({"include_quant": True, "include_ml": True, "include_sp05": True, "include_regime": False, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, False, None),
        "abl_without_portfolio": ({"include_quant": True, "include_ml": True, "include_sp05": True, "include_regime": True, "include_portfolio": False, "include_confidence": True, "include_uncertainty": True}, False, None),
        "abl_without_confidence_unc": ({"include_quant": True, "include_ml": True, "include_sp05": True, "include_regime": True, "include_portfolio": True, "include_confidence": False, "include_uncertainty": False}, False, None),
        "abl_no_trade_disabled": ({"include_quant": True, "include_ml": True, "include_sp05": True, "include_regime": True, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, True, None),
        "abl_reward_return_only": ({"include_quant": True, "include_ml": True, "include_sp05": True, "include_regime": True, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, False, RewardConfig(w_return=100.0, w_dd=0.0, w_risk_reject=0.0)),
    }
    if quant_active:
        ablation_specs["abl_without_quant_ml_only"] = ({"include_quant": False, "include_ml": True, "include_sp05": True, "include_regime": True, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, False, None)
        ablation_specs["abl_without_ml_quant_only"] = ({"include_quant": True, "include_ml": False, "include_sp05": True, "include_regime": True, "include_portfolio": True, "include_confidence": True, "include_uncertainty": True}, False, None)

    full_key = "full_hybrid_ppo_seed42" if quant_active else "full_ml_ppo_seed42"
    ablation_results = {
        full_key: {
            "val_sharpe": train_sum["multiseed_runs"]["42"]["val_metrics_best_ckpt"]["sharpe"],
            "val_net_return": train_sum["multiseed_runs"]["42"]["val_metrics_best_ckpt"]["net_return"],
            "val_max_drawdown": train_sum["multiseed_runs"]["42"]["val_metrics_best_ckpt"]["max_drawdown"],
            "val_no_trade_rate": train_sum["multiseed_runs"]["42"]["val_metrics_best_ckpt"]["no_trade_rate"],
        }
    }
    print("\n=== Running Controlled Validation Ablations ===", flush=True)
    for abl_name, (flags, dis_nt, r_cfg) in ablation_specs.items():
        print(f"Running {abl_name}...", flush=True)
        res = train_single_ppo_run(
            df, abl_name, seed=42, total_timesteps=60_000, eval_freq=20_000,
            lr=hp["lr"], ent_coef=hp["ent_coef"], net_arch=hp["net_arch"],
            ablation_flags=flags, disable_no_trade=dis_nt, reward_config=r_cfg,
        )
        vm = res["val_metrics_best_ckpt"]
        ablation_results[abl_name] = {
            "val_sharpe": vm["sharpe"],
            "val_net_return": vm["net_return"],
            "val_max_drawdown": vm["max_drawdown"],
            "val_no_trade_rate": vm["no_trade_rate"],
            "val_score": res["best_val_score"],
        }
    (ART_DIR / "ablation" / "ablation_validation_results.json").write_text(json.dumps(ablation_results, indent=2), encoding="utf-8")

    # 2. Freeze Best Seed Checkpoint using Pre-Declared Validation Rule (median/best val_score)
    runs = train_sum["multiseed_runs"]
    best_seed = max(runs, key=lambda s: runs[s]["best_val_score"])
    best_run = runs[best_seed]
    src_ckpt = ROOT / best_run["best_checkpoint_path"]
    src_scaler = src_ckpt.parent / "context_scaler.json"

    quant_active = any(bool(df[f"qp_0{i}_valid"].any()) for i in range(1, 5))
    ckpt_filename = "ppo_selector_hybrid_final.zip" if quant_active else "ppo_selector_ml_only_diagnostic.zip"
    mode_label = (
        "FULL_HYBRID (QP-01..QP-04 authentic + SP-01..SP-04 ML V2 + SP-05 risk context)"
        if quant_active
        else "ML_ONLY_DIAGNOSTIC (QP-01..QP-04 unavailable; quant_layer empty)"
    )

    final_ckpt = FINAL_MODEL_DIR / ckpt_filename
    final_scaler = FINAL_MODEL_DIR / "context_scaler.json"
    shutil.copy2(src_ckpt, final_ckpt)
    shutil.copy2(src_scaler, final_scaler)

    frozen_cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_label,
        "checkpoint_filename": ckpt_filename,
        "quant_active": quant_active,
        "selected_seed": best_seed,
        "selection_rule": "Highest Validation composite score (val_sharpe - 0.5 * |val_max_drawdown|)",
        "best_val_score": best_run["best_val_score"],
        "hyperparameters": best_run["hyperparameters"],
        "reward_config": best_run["reward_config"],
        "checkpoint_sha256": hashlib.sha256(final_ckpt.read_bytes()).hexdigest(),
        "scaler_sha256": hashlib.sha256(final_scaler.read_bytes()).hexdigest(),
    }
    (ART_DIR / "configs" / "frozen_selector_config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    (FINAL_MODEL_DIR / "frozen_selector_config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    # 3. FINAL EVALUATION ON UNTOUCHED TEST & PREVIOUSLY EXPOSED HOLDOUT (ONCE ONLY!)
    print("\n=== Final Untouched Test & Holdout Evaluation ===", flush=True)
    scaler = json.loads(final_scaler.read_text(encoding="utf-8"))
    baselines = json.loads((ART_DIR / "evaluation" / "baseline_comparison.json").read_text(encoding="utf-8"))

    # Evaluate all 3 seeds on Test & Holdout for seed-dispersion reporting (without changing frozen selection!)
    seed_evals: dict[str, dict[str, Any]] = {"test": {}, "final_holdout": {}}
    best_rets: dict[str, pd.Series] = {}

    for s, rinfo in runs.items():
        m = MaskablePPO.load(ROOT / rinfo["best_checkpoint_path"], device="cpu")
        sc_s = json.loads((ROOT / rinfo["best_checkpoint_path"]).with_name("context_scaler.json").read_text(encoding="utf-8"))

        def pfn(env, obs, mask, _m=m):
            act, _ = _m.predict(obs, action_masks=mask, deterministic=True)
            return int(act)

        for sp in ("test", "final_holdout"):
            r_ser, st = evaluate_policy_on_split(df, sp, sc_s, pfn, oneway_cost_bps=15.0, seed=int(s))
            seed_evals[sp][f"seed_{s}"] = st
            if s == best_seed:
                best_rets[sp] = r_ser

    # Robustness cost sensitivity on frozen best seed (15, 25, 35 bps one-way)
    m_best = MaskablePPO.load(final_ckpt, device="cpu")

    def best_pfn(env, obs, mask):
        act, _ = m_best.predict(obs, action_masks=mask, deterministic=True)
        return int(act)

    cost_sens = {}
    for bps in (15.0, 25.0, 35.0):
        _, st_t = evaluate_policy_on_split(df, "test", scaler, best_pfn, oneway_cost_bps=bps, seed=int(best_seed))
        cost_sens[f"{int(bps)}_bps_oneway"] = {"sharpe": st_t["sharpe"], "net_return": st_t["net_return"], "max_drawdown": st_t["max_drawdown"]}

    final_eval = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode_label,
        "quant_active": quant_active,
        "checkpoint_filename": ckpt_filename,
        "frozen_selected_seed": best_seed,
        "multiseed_test": seed_evals["test"],
        "multiseed_final_holdout_previously_exposed": seed_evals["final_holdout"],
        "selected_ppo_test": seed_evals["test"][f"seed_{best_seed}"],
        "selected_ppo_holdout": seed_evals["final_holdout"][f"seed_{best_seed}"],
        "test_seed_sharpe_mean": round(float(np.mean([v["sharpe"] for v in seed_evals["test"].values()])), 3),
        "test_seed_sharpe_std": round(float(np.std([v["sharpe"] for v in seed_evals["test"].values()])), 3),
        "baselines_test": baselines["splits"]["test"],
        "baselines_holdout": baselines["splits"]["final_holdout"],
        "exploratory_cost_sensitivity_test": cost_sens,
    }
    (ART_DIR / "evaluation" / "final_test_evaluation.json").write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    # Generate comparison & training plots
    _generate_plots(train_sum, final_eval, best_rets, df, scaler, best_pfn)
    print("Final evaluation & plots saved!", flush=True)
    return final_eval


def _generate_plots(train_sum, final_eval, best_rets, df, scaler, best_pfn):
    pdir = ART_DIR / "plots"
    # 1. Multi-seed Validation Sharpe learning curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, r in train_sum["multiseed_runs"].items():
        hist = r["eval_history"]
        ax.plot([h["timesteps"] for h in hist], [h["val_sharpe"] for h in hist], marker="o", label=f"Seed {s}")
    ax.set_title("MaskablePPO Selector — Validation Sharpe Across Training Timesteps")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Validation Sharpe")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(pdir / "ppo_training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Untouched Test Equity Curves: PPO vs Top Baselines
    r_ppo = best_rets["test"]
    _, _ = None, None
    r_sp02, _ = evaluate_policy_on_split(df, "test", scaler, lambda e, o, m: 5 if m[5] else 8, oneway_cost_bps=15.0)
    r_maj, _ = evaluate_policy_on_split(
        df, "test", scaler,
        lambda e, o, m: max([i for i in (4,5,6,7) if m[i]], key=lambda i: float(e._cur_df.iloc[e._t][f"sp_0{i-3}_dir_score"])) if any(m[4:8]) else 8,
        oneway_cost_bps=15.0,
    )
    sub_t = df[df["meta_split"] == "test"].dropna(subset=["exec_ret_1d"])
    r_ew = sub_t.groupby("date")["exec_ret_1d"].mean().reindex(r_ppo.index).fillna(0.0)

    series_list = [
        (f"PPO Selector (Sh={final_eval['selected_ppo_test']['sharpe']:.2f})", r_ppo),
        (f"SP-02 Alone (Sh={final_eval['baselines_test']['SP_02_MeanReversion_Alone']['sharpe']:.2f})", r_sp02),
        (f"EW Eval-30 B&H (Sh={final_eval['baselines_test']['Buy_and_Hold_Eval30_EW']['sharpe']:.2f})", r_ew),
    ]
    if final_eval.get("quant_active") and "Quant_Majority_Vote" in final_eval["baselines_test"]:
        r_qmaj, _ = evaluate_policy_on_split(
            df, "test", scaler,
            lambda e, o, m: max([i for i in (0, 1, 2, 3) if m[i]], key=lambda i: float(e._cur_df.iloc[e._t][f"qp_0{i+1}_dir_score"])) if any(m[:4]) else 8,
            oneway_cost_bps=15.0,
        )
        series_list.insert(1, (f"Quant Maj Vote (Sh={final_eval['baselines_test']['Quant_Majority_Vote']['sharpe']:.2f})", r_qmaj))

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for name, ser in series_list:
        eq = (1.0 + ser).cumprod()
        ax.plot(eq.index, eq.values, label=name)
    mode_tag = "Full Hybrid Quant + ML" if final_eval.get("quant_active") else "ML-Only Mode"
    ax.set_title(f"Unexposed Test (2024-10-15 to 2025-10-06) — PPO Selector ({mode_tag}) vs Baselines")
    ax.set_ylabel("Growth of 1.0 INR")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(pdir / "test_equity_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_ablations_and_final_evaluation()

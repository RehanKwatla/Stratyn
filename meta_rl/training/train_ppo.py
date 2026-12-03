"""Phase 7: Multi-Seed MaskablePPO Strategy Selector Training with Validation Selection & Resume."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback

from meta_rl.environment.reward_function import RewardConfig
from meta_rl.environment.trading_env import HybridStrategySelectorEnv
from meta_rl.training.baselines import evaluate_policy_on_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "meta_rl" / "hybrid_experience_eval30.parquet"
ART_DIR = ROOT / "artifacts" / "meta_rl"
CKPT_DIR = ART_DIR / "checkpoints"
LOG_DIR = ART_DIR / "training_logs"
CFG_DIR = ART_DIR / "configs"


class ValidationCheckpointCallback(BaseCallback):
    """Periodically evaluate on full chronological Validation split and save best checkpoint."""

    def __init__(
        self,
        df: pd.DataFrame,
        context_scaler: dict[str, Any],
        eval_freq: int,
        save_dir: Path,
        seed: int,
        ablation_flags: dict[str, bool] | None = None,
        disable_no_trade: bool = False,
        reward_config: RewardConfig | None = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.df = df
        self.context_scaler = context_scaler
        self.eval_freq = eval_freq
        self.save_dir = save_dir
        self.seed = seed
        self.ablation_flags = ablation_flags
        self.disable_no_trade = disable_no_trade
        self.reward_config = reward_config
        self.best_val_score = -999.0
        self.history: list[dict[str, Any]] = []
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        # Save periodic checkpoint for resume safety
        self.model.save(self.save_dir / "latest_checkpoint.zip")

        def ppo_policy(env, obs, mask):
            act, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
            return int(act)

        _, val_stats = evaluate_policy_on_split(
            self.df, "val", self.context_scaler, ppo_policy,
            ablation_flags=self.ablation_flags, seed=self.seed
        )
        # Selection score balances Validation Sharpe and bounded drawdown (never Test!)
        val_score = float(val_stats["sharpe"] - 0.5 * abs(val_stats["max_drawdown"]))
        entry = {
            "timesteps": int(self.num_timesteps),
            "val_sharpe": val_stats["sharpe"],
            "val_net_return": val_stats["net_return"],
            "val_max_drawdown": val_stats["max_drawdown"],
            "val_no_trade_rate": val_stats["no_trade_rate"],
            "val_action_dist": val_stats["action_distribution"],
            "val_score": round(val_score, 4),
        }
        self.history.append(entry)
        if val_score > self.best_val_score:
            self.best_val_score = val_score
            self.model.save(self.save_dir / "best_val_model.zip")
        if self.verbose:
            print(
                f"  [seed={self.seed} step={self.num_timesteps:,}] "
                f"val_sh={val_stats['sharpe']:+.3f} val_ret={val_stats['net_return']:+.4f} "
                f"dd={val_stats['max_drawdown']:.4f} NT={val_stats['no_trade_rate']:.2f} best={self.best_val_score:.3f}",
                flush=True,
            )
        return True


def train_single_ppo_run(
    df: pd.DataFrame,
    run_name: str,
    seed: int = 42,
    total_timesteps: int = 120_000,
    eval_freq: int = 20_000,
    lr: float = 3e-4,
    ent_coef: float = 0.03,
    n_steps: int = 1024,
    batch_size: int = 256,
    n_epochs: int = 8,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    net_arch: list[int] | None = None,
    ablation_flags: dict[str, bool] | None = None,
    disable_no_trade: bool = False,
    reward_config: RewardConfig | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_env = HybridStrategySelectorEnv(
        df=df,
        split_name="train",
        episode_length=120,
        oneway_cost_bps=15.0,
        ablation_flags=ablation_flags,
        disable_no_trade=disable_no_trade,
        reward_config=reward_config,
    )
    scaler = base_env.context_scaler
    env = ActionMasker(base_env, lambda e: e.action_masks())
    env.reset(seed=seed)

    run_dir = CKPT_DIR / run_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save context scaler with run
    (run_dir / "context_scaler.json").write_text(json.dumps(scaler), encoding="utf-8")

    cb = ValidationCheckpointCallback(
        df=df,
        context_scaler=scaler,
        eval_freq=eval_freq,
        save_dir=run_dir,
        seed=seed,
        ablation_flags=ablation_flags,
        disable_no_trade=disable_no_trade,
        reward_config=reward_config,
    )

    policy_kwargs = {"net_arch": dict(pi=net_arch or [128, 64], vf=net_arch or [128, 64])}
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=lr,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=0.2,
        ent_coef=ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device="cpu",
        verbose=0,
    )

    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    model.save(run_dir / "final_model.zip")

    # Evaluate best validation checkpoint on Val
    best_model = MaskablePPO.load(run_dir / "best_val_model.zip", device="cpu")

    def best_fn(e, obs, mask):
        act, _ = best_model.predict(obs, action_masks=mask, deterministic=True)
        return int(act)

    _, val_best = evaluate_policy_on_split(
        df, "val", scaler, best_fn, ablation_flags=ablation_flags, seed=seed
    )

    meta = {
        "run_name": run_name,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "hyperparameters": {
            "lr": lr, "ent_coef": ent_coef, "n_steps": n_steps, "batch_size": batch_size,
            "n_epochs": n_epochs, "gamma": gamma, "gae_lambda": gae_lambda,
            "net_arch": net_arch or [128, 64],
        },
        "ablation_flags": ablation_flags,
        "disable_no_trade": disable_no_trade,
        "reward_config": (reward_config or RewardConfig()).to_dict(),
        "best_val_score": cb.best_val_score,
        "val_metrics_best_ckpt": val_best,
        "eval_history": cb.history,
        "elapsed_sec": round(time.time() - t0, 2),
        "best_checkpoint_path": str((run_dir / "best_val_model.zip").relative_to(ROOT)),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_hyperparam_and_multiseed_training() -> dict[str, Any]:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    quant_active = any(bool(df[f"qp_0{i}_valid"].any()) for i in range(1, 5))
    hp_prefix = "hybrid_hp" if quant_active else "hp"
    run_base = "hybrid_main_ppo" if quant_active else "main_ppo"

    # 1. Validation-only Hyperparameter Matrix (2 configs on seed 42)
    print(f"=== Hyperparameter Selection on Validation ONLY (seed=42, quant_active={quant_active}) ===", flush=True)
    hp_candidates = [
        {"name": f"{hp_prefix}_base_ent03", "lr": 3e-4, "ent_coef": 0.03, "net_arch": [128, 64]},
        {"name": f"{hp_prefix}_reg_ent06", "lr": 1.5e-4, "ent_coef": 0.06, "net_arch": [64, 64]},
    ]
    hp_results = {}
    for hp in hp_candidates:
        print(f"\nTraining candidate {hp['name']}...", flush=True)
        res = train_single_ppo_run(
            df, hp["name"], seed=42, total_timesteps=80_000, eval_freq=20_000,
            lr=hp["lr"], ent_coef=hp["ent_coef"], net_arch=hp["net_arch"],
        )
        hp_results[hp["name"]] = res

    best_hp_name = max(hp_results, key=lambda k: hp_results[k]["best_val_score"])
    best_hp = [c for c in hp_candidates if c["name"] == best_hp_name][0]
    print(f"\nSelected HP config on Val: {best_hp_name} (val_score={hp_results[best_hp_name]['best_val_score']:.4f})", flush=True)

    # 2. Multi-Seed Training (3 independent seeds: 42, 123, 777)
    print(f"\n=== Multi-Seed MaskablePPO Training ({run_base}, seeds 42, 123, 777) ===", flush=True)
    seeds = [42, 123, 777]
    multiseed = {}
    for s in seeds:
        print(f"\nTraining {run_base} seed={s}...", flush=True)
        multiseed[str(s)] = train_single_ppo_run(
            df, run_base, seed=s, total_timesteps=120_000, eval_freq=20_000,
            lr=best_hp["lr"], ent_coef=best_hp["ent_coef"], net_arch=best_hp["net_arch"],
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "FULL_HYBRID" if quant_active else "ML_ONLY_DIAGNOSTIC",
        "quant_active": quant_active,
        "selected_hyperparams": best_hp,
        "hyperparam_search_val": {k: {"best_val_score": v["best_val_score"], "val_sharpe": v["val_metrics_best_ckpt"]["sharpe"]} for k, v in hp_results.items()},
        "multiseed_runs": multiseed,
    }
    if quant_active and (LOG_DIR / "ppo_training_summary.json").exists():
        # Preserve previous ML-only diagnostic training log separately
        diag_log = LOG_DIR / "ppo_ml_only_diagnostic_summary.json"
        if not diag_log.exists():
            diag_log.write_text((LOG_DIR / "ppo_training_summary.json").read_text(encoding="utf-8"), encoding="utf-8")
    (LOG_DIR / "ppo_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_hyperparam_and_multiseed_training()

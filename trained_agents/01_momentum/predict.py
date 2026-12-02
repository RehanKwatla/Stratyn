"""Standalone prediction script for the trained SP-01 Momentum Policy.
Usage:
    python predict.py [--artifact-dir PATH] [--symbol SYMBOL] [--position POS] [--profile PROFILE]

Examples:
    python predict.py
    python predict.py --symbol RELIANCE --position 0
    python predict.py --symbol INFY --position 1
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from sp01_features import ACTION_NAMES, DEFAULT_PROFILE, PROFILE_FEATURES
from sp01_model import MomentumPolicy

def main():
    parser = argparse.ArgumentParser(description="Run inference using trained SP-01 Momentum Policy.")
    parser.add_argument("--artifact-dir", type=str, default="./sp01_momentum_artifacts",
                        help="Path to artifacts directory or momentum_policy.pt file")
    parser.add_argument("--symbol", type=str, default="RELIANCE",
                        help="Symbol to test prediction on (from data_prepared/)")
    parser.add_argument("--position", type=int, default=0, choices=[-1, 0, 1],
                        help="Current position: 0=flat, 1=long, -1=short")
    parser.add_argument("--risk", type=float, default=0.5, help="Trader risk tolerance [0.0, 1.0]")
    parser.add_argument("--patience", type=float, default=0.5, help="Trader patience [0.0, 1.0]")
    parser.add_argument("--aggressiveness", type=float, default=0.5, help="Trader aggressiveness [0.0, 1.0]")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    art_dir = Path(args.artifact_dir)
    if not (art_dir / "momentum_policy.pt").exists() and not art_dir.name.endswith(".pt"):
        print(f"Error: Model artifact not found at {art_dir}")
        sys.exit(1)

    print(f"Loading trained policy from {art_dir} on {args.device}...")
    policy = MomentumPolicy.load(art_dir, device=args.device)
    print(f"Successfully loaded policy: {policy.config.get('model_name', 'SP-01 Momentum Policy')} (v{policy.config.get('version', '1.0.0')})")
    print(f"Temperature: {policy.temperature:.3f} | Allow Short: {policy.allow_short}")

    # Load symbol data and benchmark
    sym_file = Path("data_prepared") / f"{args.symbol}.csv"
    bench_file = Path("data_prepared") / f"{policy.config['data']['benchmark']}.csv"

    if not sym_file.exists() or not bench_file.exists():
        print(f"Sample data not found for {args.symbol} or benchmark.")
        return

    sym_df = pd.read_csv(sym_file, index_col=0, parse_dates=True)
    bench_df = pd.read_csv(bench_file, index_col=0, parse_dates=True)

    profile = {
        "risk_tolerance": args.risk,
        "patience": args.patience,
        "aggressiveness": args.aggressiveness
    }

    pos_name = {0: "FLAT", 1: "LONG", -1: "SHORT"}[args.position]
    print(f"\n--- Prediction for {args.symbol} as of {sym_df.index[-1].date()} ---")
    print(f"Current Position: {pos_name} ({args.position})")
    print(f"Trader Profile:   Risk={args.risk:.2f}, Patience={args.patience:.2f}, Aggressiveness={args.aggressiveness:.2f}")

    state = policy.state_from_ohlcv(sym_df, bench_df, position=args.position, profile=profile)
    out = policy.predict(state)

    print("\n" + "=" * 50)
    print(f"PREDICTED ACTION:     {out['action_name']} (ID: {out['action']})")
    print(f"CONFIDENCE:           {out['confidence'] * 100:.2f}%")
    print(f"PREDICTION ENTROPY:   {out['entropy']:.4f}")
    print("ACTION PROBABILITIES:")
    for name, p, v in zip(ACTION_NAMES, out["action_probs"], out["valid_actions"]):
        valid_tag = "[VALID]" if v else "[INVALID]"
        bar = "#" * int(p * 30)
        print(f"  {name:6s}: {p*100:5.1f}%  {valid_tag:9s} {bar}")
    print("=" * 50)

if __name__ == "__main__":
    main()


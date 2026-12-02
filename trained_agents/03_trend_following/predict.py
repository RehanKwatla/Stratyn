"""SP-03 Trend-Following Policy - Standalone Predict CLI and Module.

Enables loading the saved policy and running inference for flat, long, and short states
without retraining or running data downloads.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Add current and parent directory to sys.path so modules can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from sp03_features import (
    ACTION_NAMES, DEFAULT_PROFILE, FEATURE_COLUMNS, N_ACTIONS, N_FEATURES,
    PROFILE_FEATURES, POSITION_ORDER, valid_action_mask,
)
from sp03_model import TrendFollowingPolicy


def get_sample_input(seq_len: int = 30) -> np.ndarray:
    """Generate deterministic synthetic feature window for quick verification."""
    rng = np.random.default_rng(42)
    # Shape (seq_len, N_FEATURES)
    return rng.normal(0.0, 1.0, size=(seq_len, N_FEATURES)).astype(np.float32)


def run_prediction_verification(model_dir: str | Path, device: str = "cpu"):
    """Run verification across flat, long, and short positions as required by Task spec."""
    print("=" * 80)
    print("SP-03 TREND-FOLLOWING POLICY: STANDALONE INFERENCE VERIFICATION")
    print(f"Loading policy from: {model_dir}")
    print(f"Target device: {device}")
    print("=" * 80)

    policy = TrendFollowingPolicy.load(model_dir, device=device)
    print("✓ Model successfully loaded from disk without retraining.")

    sample_seq = get_sample_input(policy.seq_len)

    states_to_test = [
        {
            "name": "Flat Position (No active trade)",
            "state": {
                "sequence": sample_seq,
                "position": 0,
                "profile": {"risk_tolerance": 0.5, "patience": 0.5, "aggressiveness": 0.5},
                "unrealized_pnl": 0.0,
                "holding_bars": 0,
            },
            "expected_invalid": [3],  # EXIT is invalid when flat
        },
        {
            "name": "Long Position (+5.2% unrealized PnL, held 14 bars)",
            "state": {
                "sequence": sample_seq,
                "position": 1,
                "profile": {"risk_tolerance": 0.5, "patience": 0.5, "aggressiveness": 0.5},
                "unrealized_pnl": 0.052,
                "holding_bars": 14,
            },
            "expected_invalid": [1, 2],  # BUY and SELL are invalid when long
        },
        {
            "name": "Short Position (-2.1% unrealized PnL, held 8 bars)",
            "state": {
                "sequence": sample_seq,
                "position": -1,
                "profile": {"risk_tolerance": 0.8, "patience": 0.2, "aggressiveness": 0.7},
                "unrealized_pnl": -0.021,
                "holding_bars": 8,
            },
            "expected_invalid": [1, 2],  # BUY and SELL are invalid when short
        },
    ]

    verification_results = []
    for test in states_to_test:
        print(f"\n--- Testing: {test['name']} ---")
        pred = policy.predict(test["state"])

        probs = pred["action_probs"]
        act = pred["action"]
        act_name = pred["action_name"]
        conf = pred["confidence"]
        valid = pred["valid_actions"]

        print(f"Predicted Action : {act_name} (id {act})")
        print(f"Confidence       : {conf:.4f}")
        print("Action Probs     : " + ", ".join([f"{name}: {probs[i]:.4f}" for i, name in enumerate(ACTION_NAMES)]))
        print("Valid Masks      : " + ", ".join([f"{name}: {valid[i]}" for i, name in enumerate(ACTION_NAMES)]))

        # Checks
        assert abs(probs.sum() - 1.0) < 1e-4, f"Probabilities do not sum to 1: {probs.sum()}"
        assert valid[act], f"Chosen action {act_name} is not valid!"
        for inv in test["expected_invalid"]:
            assert not valid[inv], f"Expected invalid action {ACTION_NAMES[inv]} was marked valid!"
            assert probs[inv] < 1e-5, f"Invalid action {ACTION_NAMES[inv]} received probability > 0: {probs[inv]}"

        print("✓ Action validity check PASSED.")
        print("✓ Output dimensions and probability distribution check PASSED.")
        verification_results.append({
            "test": test["name"],
            "action": act_name,
            "confidence": conf,
            "status": "PASSED"
        })

    # Batch test
    print("\n--- Testing Batch Inference ---")
    batch_seq = np.stack([sample_seq] * 4, axis=0)
    batch_state = {
        "sequence": batch_seq,
        "position": [0, 1, -1, 0],
        "profile": [0.5, 0.5, 0.5],
        "unrealized_pnl": [0.0, 0.03, -0.01, 0.0],
        "holding_bars": [0, 10, 5, 0],
    }
    batch_pred = policy.predict(batch_state)
    assert len(batch_pred["action"]) == 4, "Batch size mismatch"
    print("✓ Batch prediction successful for 4 concurrent states.")
    print("Batch Actions:", batch_pred["action_name"])
    print("Batch Confidences:", [round(float(c), 3) for c in batch_pred["confidence"]])

    print("\n" + "=" * 80)
    print("ALL MODEL VERIFICATION TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return verification_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SP-03 Trend-Following Policy Predict CLI")
    parser.add_argument("--model-dir", type=str, default="outputs/sp03_trend_following",
                        help="Directory containing trend_following_policy.pt")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    run_prediction_verification(args.model_dir, device=args.device)

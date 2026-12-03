"""Reproducible Hybrid STRATYN Retraining Pipeline (gates strictly on authentic Quant Layer recovery)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from meta_rl.data.dataset_validator import validate_experience_dataset
from meta_rl.data.oof_experience_generator import generate_hybrid_experience_dataset
from meta_rl.experts.adapter_registry import ExpertRegistry
from meta_rl.experts.quant_adapters import (
    EXPECTED_QUANT_SUBMODULE_URL,
    load_authentic_quant_risk_controller,
    verify_quant_layer_artifacts,
)
from meta_rl.training.ablations_and_eval import run_ablations_and_final_evaluation
from meta_rl.training.baselines import run_all_baselines
from meta_rl.training.train_ppo import run_hyperparam_and_multiseed_training

ROOT = Path(__file__).resolve().parents[2]


def check_hybrid_readiness() -> dict:
    registry = ExpertRegistry()
    reg_status = registry.verify_all()
    q_artifacts = verify_quant_layer_artifacts()
    risk_ok, _, risk_reason = load_authentic_quant_risk_controller()
    return {
        "ml_v2_ready": bool(reg_status["ml_v2_ready"]),
        "quant_ready": bool(reg_status["quant_ready"]),
        "quant_artifacts": q_artifacts,
        "quant_risk_controller_ready": bool(risk_ok),
        "quant_risk_controller_reason": risk_reason,
        "full_hybrid_unblocked": bool(reg_status["ml_v2_ready"] and reg_status["quant_ready"] and q_artifacts["authentic_ready"] and risk_ok),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="STRATYN Hybrid Quant + ML Meta-RL Retraining Orchestrator")
    parser.add_argument("--check-only", action="store_true", help="Verify Quant + ML V2 readiness without running training")
    parser.add_argument("--allow-diagnostic", action="store_true", help="Allow ML-only diagnostic run if Quant Layer is absent")
    args = parser.parse_args(argv)

    status = check_hybrid_readiness()
    print(json.dumps(status, indent=2), flush=True)

    if args.check_only:
        return 0 if status["full_hybrid_unblocked"] else 2

    if not status["full_hybrid_unblocked"] and not args.allow_diagnostic:
        print(
            "\nBLOCKED: Authentic Quant Layer is not recovered under quant_layer/.\n"
            f"Restore {EXPECTED_QUANT_SUBMODULE_URL} into {ROOT / 'quant_layer'} "
            "or see reports/QUANT_RECOVERY_REQUEST.md.",
            file=sys.stderr,
            flush=True,
        )
        return 2

    generate_hybrid_experience_dataset()
    rep = validate_experience_dataset()
    if not rep.get("all_passed", False):
        print("FAILED dataset validation gate.", file=sys.stderr)
        return 1
    run_all_baselines()
    run_hyperparam_and_multiseed_training()
    run_ablations_and_final_evaluation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

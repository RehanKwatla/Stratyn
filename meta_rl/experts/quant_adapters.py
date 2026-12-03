"""Quant Layer adapters (QP-01..QP-04) & RiskController contract — fail-closed when authentic quant_layer/ is absent."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from meta_rl.experts.base_adapter import BaseDirectionalAdapter
from meta_rl.experts.ml_v2_adapters import _ensure_ohlcv_columns
from meta_rl.experts.schemas import SpecialistOutput

ROOT = Path(__file__).resolve().parents[2]
QUANT_ROOT = ROOT / "quant_layer"

EXPECTED_QUANT_SUBMODULE_URL = "https://github.com/RehanKwatla/Quant-Layer-Stratyn.git"
EXPECTED_QUANT_COMMIT_SHA = "7a8dc671fe5b9c53157371fd2fd861ab346c0678"
EXPECTED_FROZEN_CONFIGS_SHA256_CRLF = "a796922e66d51f24ee0bd07b5029bcfc2f20215195688cf92fba6832bec17bdb"
EXPECTED_FROZEN_CONFIGS_SHA256_LF = "4cb27c71986310f8a2933caa3a331dbb91beee0668e88fa0f3459eb68026c83d"

# Canonicalized configuration / policy SHA-256 references recorded in STRATYN Phase 2.2 / 2.6 audits
EXPECTED_QUANT_STRATEGY_HASHES = {
    "QP-01": "7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9",
    "QP-02": "C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8",
    "QP-03": "17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1",
    "QP-04": "8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99",
}
EXPECTED_PHASE_2_6_POLICY_HASH = "8B88D653A3F294398F88B21AE9F04DC76F9D5B15D847C8E60C38577FFF0C426D"


def _format_quant_df(df: pd.DataFrame) -> pd.DataFrame:
    """Self-contained OHLCV formatter matching Quant Engine lowercase + UTC timestamp contract."""
    w = _ensure_ohlcv_columns(df).copy()
    w = w.rename(columns={c: c.lower() for c in w.columns})
    if "timestamp" not in w.columns:
        if "date" in w.columns:
            w["timestamp"] = pd.to_datetime(w["date"], utc=True)
        else:
            w["timestamp"] = pd.to_datetime(w.index, utc=True)
    else:
        w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True)
    if "adj_close" not in w.columns and "close" in w.columns:
        w["adj_close"] = w["close"]
    return w.sort_values("timestamp").reset_index(drop=True)


def verify_quant_layer_artifacts() -> dict[str, Any]:
    """Verify presence and canonicalized/LF-normalized SHA-256 manifests for authentic quant_layer/."""
    frozen_cfg = QUANT_ROOT / "artifacts" / "quant" / "phase_2_2" / "calibration" / "frozen_configs.json"
    accepted_pol = QUANT_ROOT / "artifacts" / "quant" / "phase_2_6" / "accepted_policies.json"
    orch_file = QUANT_ROOT / "models" / "quant_engine" / "strategy_orchestrator.py"
    risk_file = QUANT_ROOT / "models" / "quant_engine" / "portfolio_risk_quant" / "risk_controller.py"
    exec_file = QUANT_ROOT / "models" / "quant_engine" / "backtesting" / "execution_simulator.py"

    present = {
        "frozen_configs_json": frozen_cfg.exists(),
        "accepted_policies_json": accepted_pol.exists(),
        "strategy_orchestrator_py": orch_file.exists(),
        "risk_controller_py": risk_file.exists(),
        "execution_simulator_py": exec_file.exists(),
    }
    if not all(present.values()):
        return {
            "authentic_ready": False,
            "reason": "MISSING_QUANT_LAYER_SOURCE",
            "present": present,
            "quant_root": str(QUANT_ROOT),
        }

    fc_raw = frozen_cfg.read_bytes()
    cfg_sha_raw = hashlib.sha256(fc_raw).hexdigest()
    cfg_sha_lf = hashlib.sha256(fc_raw.replace(b"\r\n", b"\n")).hexdigest()
    fc_ok = cfg_sha_raw == EXPECTED_FROZEN_CONFIGS_SHA256_CRLF or cfg_sha_lf == EXPECTED_FROZEN_CONFIGS_SHA256_LF

    fc_json = json.loads(fc_raw.decode("utf-8"))
    key_map = {"QP-01": "momentum", "QP-02": "mean_reversion", "QP-03": "trend", "QP-04": "breakout"}
    strat_hash_checks = {}
    for qid, sname in key_map.items():
        cfg_obj = fc_json.get("strategies", {}).get(sname, {}).get("config", {})
        canon_h = hashlib.sha256(json.dumps(cfg_obj, sort_keys=True).encode("utf-8")).hexdigest().upper()
        strat_hash_checks[qid] = canon_h == EXPECTED_QUANT_STRATEGY_HASHES[qid]

    ap_json = json.loads(accepted_pol.read_text(encoding="utf-8"))
    ap_canon_h = hashlib.sha256(json.dumps(ap_json, sort_keys=True).encode("utf-8")).hexdigest().upper()
    policy_ok = ap_canon_h == EXPECTED_PHASE_2_6_POLICY_HASH

    all_ok = fc_ok and all(strat_hash_checks.values()) and policy_ok
    return {
        "authentic_ready": all_ok,
        "reason": "OK" if all_ok else "QUANT_HASH_VERIFICATION_FAILED",
        "present": present,
        "frozen_configs_lf_match": fc_ok,
        "frozen_configs_sha256_lf": cfg_sha_lf,
        "strategy_canonical_hash_matches": strat_hash_checks,
        "accepted_policy_sha256": ap_canon_h,
        "accepted_policy_match": policy_ok,
        "quant_root": str(QUANT_ROOT),
    }


def load_authentic_quant_risk_controller() -> tuple[bool, Any | None, str]:
    """Load authentic quant_layer RiskController when present; otherwise fail closed cleanly."""
    risk_file = QUANT_ROOT / "models" / "quant_engine" / "portfolio_risk_quant" / "risk_controller.py"
    if not risk_file.exists():
        return False, None, "MISSING_QUANT_LAYER_SOURCE"
    try:
        if str(QUANT_ROOT) not in sys.path:
            sys.path.insert(0, str(QUANT_ROOT))
        from models.quant_engine.portfolio_risk_quant.risk_controller import RiskController  # type: ignore
        return True, RiskController, "OK"
    except Exception as exc:
        return False, None, f"QUANT_RISK_LOAD_ERROR:{type(exc).__name__}:{exc}"


class AuthenticQuantAdapter(BaseDirectionalAdapter):
    """Wraps authentic quant_layer/ frozen strategy when present; fails closed with valid=False when absent."""

    _NAME_MAP = {
        "QP-01": "momentum_quant",
        "QP-02": "mean_reversion_quant",
        "QP-03": "trend_following_quant",
        "QP-04": "breakout_quant",
    }
    _STRATEGY_ID_MAP = {
        "QP-01": "momentum_quant_v2_2",
        "QP-02": "mean_reversion_quant_v2_2",
        "QP-03": "trend_quant_v2_2",
        "QP-04": "breakout_quant_v2_2",
    }

    def __init__(self, specialist_id: str):
        if specialist_id not in self._NAME_MAP:
            raise ValueError(f"Unknown Quant specialist_id: {specialist_id}")
        self.specialist_id = specialist_id
        self.expert_type = "quant"
        self.name = self._NAME_MAP[specialist_id]
        self.expected_strategy_hash = EXPECTED_QUANT_STRATEGY_HASHES[specialist_id]
        self._available = False
        self._error: str | None = None
        self._strategy = None
        self._frozen_configs_sha256: str | None = None
        self._load_authentic()

    def _load_authentic(self) -> None:
        frozen_cfg = QUANT_ROOT / "artifacts" / "quant" / "phase_2_2" / "calibration" / "frozen_configs.json"
        orch_file = QUANT_ROOT / "models" / "quant_engine" / "strategy_orchestrator.py"
        if not frozen_cfg.exists() or not orch_file.exists():
            self._available = False
            self._error = "MISSING_QUANT_LAYER_SOURCE"
            return
        try:
            self._frozen_configs_sha256 = hashlib.sha256(frozen_cfg.read_bytes()).hexdigest()
            if str(QUANT_ROOT) not in sys.path:
                sys.path.insert(0, str(QUANT_ROOT))
            from models.quant_engine.strategy_orchestrator import StrategyOrchestrator  # type: ignore

            target_id = self._STRATEGY_ID_MAP[self.specialist_id]
            strats = StrategyOrchestrator.load_frozen_strategies(frozen_cfg)
            for st in strats:
                if getattr(st, "strategy_id", None) == target_id:
                    self._strategy = st
                    self._available = True
                    return
            self._error = f"STRATEGY_NOT_FOUND:{target_id}"
        except Exception as exc:
            self._available = False
            self._error = f"QUANT_LOAD_ERROR:{type(exc).__name__}:{exc}"

    def verify_integrity(self) -> dict[str, Any]:
        return {
            "specialist_id": self.specialist_id,
            "available": self._available,
            "error": self._error,
            "quant_root": str(QUANT_ROOT),
            "expected_strategy_hash": self.expected_strategy_hash,
            "frozen_configs_sha256": self._frozen_configs_sha256,
            "expected_frozen_configs_sha256_lf": EXPECTED_FROZEN_CONFIGS_SHA256_LF,
        }

    def predict(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        bench_df: pd.DataFrame | None = None,
        position_state: int = 0,
    ) -> SpecialistOutput:
        ts = str(pd.Timestamp(stock_df["date"].iloc[-1]).date()) if "date" in stock_df.columns and len(stock_df) > 0 else ""
        if not self._available or self._strategy is None:
            return SpecialistOutput(
                specialist_id=self.specialist_id,
                expert_type=self.expert_type,
                name=self.name,
                proposed_action="ABSTAIN",
                direction=0,
                validity=False,
                timestamp=ts,
                error=self._error or "MISSING_QUANT_LAYER_SOURCE",
            )
        try:
            qdf = _format_quant_df(stock_df)
            sig = self._strategy.generate_signal(qdf, symbol=symbol)
            if not getattr(sig, "valid", False):
                meta = getattr(sig, "metadata", {}) or {}
                return SpecialistOutput(
                    specialist_id=self.specialist_id,
                    expert_type=self.expert_type,
                    name=self.name,
                    proposed_action="ABSTAIN",
                    direction=0,
                    validity=False,
                    timestamp=ts,
                    error=str(meta.get("reason", "INVALID_QUANT_SIGNAL")),
                )
            dir_raw = getattr(sig.direction, "value", str(sig.direction))
            dval = int(dir_raw == "LONG") - int(dir_raw == "SHORT")
            if dval > 0:
                act = "BUY" if position_state == 0 else "HOLD"
            elif dval < 0:
                act = "EXIT" if position_state == 1 else "SELL"
            else:
                act = "HOLD"
            risk_est = float(getattr(sig, "estimated_risk", 0.05) or 0.05)
            return SpecialistOutput(
                specialist_id=self.specialist_id,
                expert_type=self.expert_type,
                name=self.name,
                proposed_action=act,
                direction=dval,
                directional_score=float(max(-1.0, min(1.0, sig.signed_strength))),
                confidence=float(max(0.0, min(1.0, sig.confidence))),
                expected_return=float(sig.expected_return),
                uncertainty=float(max(0.0, min(1.0, risk_est * 5.0))),
                validity=True,
                timestamp=ts,
                source_hash=self._frozen_configs_sha256,
                diagnostic_metadata={"frozen_configs_sha256": self._frozen_configs_sha256},
            )
        except Exception as exc:
            return SpecialistOutput(
                specialist_id=self.specialist_id,
                expert_type=self.expert_type,
                name=self.name,
                proposed_action="ABSTAIN",
                direction=0,
                validity=False,
                timestamp=ts,
                error=f"QUANT_PREDICT_ERROR:{type(exc).__name__}:{exc}",
            )

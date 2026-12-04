"""Decision reproducibility hash & audit record builder (H5.5)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from integration.orchestration.contracts import DecisionAuditRecord, OrchestrationDecision


def compute_inputs_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def build_audit_record(decision: OrchestrationDecision, config_version: str) -> DecisionAuditRecord:
    return DecisionAuditRecord(
        decision_id=decision.decision_id,
        symbol=decision.symbol,
        action=decision.action,
        paper_trading_only=True,
        inputs_hash=decision.inputs_hash,
        policy_version=decision.meta_policy.policy_version,
        config_version=config_version,
        decision_json=decision.model_dump(mode="json"),
        created_at_utc=decision.decision_timestamp_utc,
    )

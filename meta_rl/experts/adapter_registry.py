"""Expert registry uniting 4 Quant slots, 4 ML V2 directional adapters, and 1 SP-05 risk adapter."""
from __future__ import annotations

from typing import Any

from meta_rl.experts.ml_v2_adapters import MLV2DirectionalAdapter, SP05RiskAdapter
from meta_rl.experts.quant_adapters import AuthenticQuantAdapter
from meta_rl.experts.schemas import ACTION_SPACE_MAPPING


class ExpertRegistry:
    def __init__(self):
        self.directional_adapters = {
            "QP-01": AuthenticQuantAdapter("QP-01"),
            "QP-02": AuthenticQuantAdapter("QP-02"),
            "QP-03": AuthenticQuantAdapter("QP-03"),
            "QP-04": AuthenticQuantAdapter("QP-04"),
            "SP-01": MLV2DirectionalAdapter("SP-01"),
            "SP-02": MLV2DirectionalAdapter("SP-02"),
            "SP-03": MLV2DirectionalAdapter("SP-03"),
            "SP-04": MLV2DirectionalAdapter("SP-04"),
        }
        self.risk_adapter = SP05RiskAdapter()

    def verify_all(self) -> dict[str, Any]:
        dir_status = {k: v.verify_integrity() for k, v in self.directional_adapters.items()}
        risk_status = self.risk_adapter.verify_integrity()
        quant_ready = all(dir_status[q]["available"] for q in ("QP-01", "QP-02", "QP-03", "QP-04"))
        ml_ready = all(dir_status[m]["all_hashes_verified"] for m in ("SP-01", "SP-02", "SP-03", "SP-04"))
        return {
            "quant_ready": quant_ready,
            "ml_v2_ready": ml_ready and risk_status["all_hashes_verified"],
            "directional": dir_status,
            "risk": risk_status,
            "action_space_mapping": ACTION_SPACE_MAPPING,
        }

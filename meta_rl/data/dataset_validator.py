"""Phase 4 Dataset Gate: Verify chronology, OOF boundaries, SP-05 separation, and zero future leakage."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "meta_rl" / "hybrid_experience_eval30.parquet"
OUT_PATH = ROOT / "artifacts" / "meta_rl" / "datasets" / "dataset_validation_report.json"


def validate_experience_dataset(data_path: Path | None = None, write_report: bool = True) -> dict[str, Any]:
    df = pd.read_parquet(data_path or DATA_PATH)
    checks: dict[str, bool] = {}

    # 1. Chronological monotonicity per symbol
    mono = all(grp["date"].is_monotonic_increasing for _, grp in df.groupby("symbol", sort=False))
    checks["chronological_per_symbol"] = mono

    # 2. Split boundary strict non-overlap
    tr = df[df["meta_split"] == "train"]
    va = df[df["meta_split"] == "val"]
    te = df[df["meta_split"] == "test"]
    ho = df[df["meta_split"] == "final_holdout"]
    checks["split_train_before_val"] = str(tr["date"].max().date()) < str(va["date"].min().date())
    checks["split_val_before_test"] = str(va["date"].max().date()) < str(te["date"].min().date())
    checks["split_test_before_holdout"] = str(te["date"].max().date()) < str(ho["date"].min().date())

    # 3. OOF provenance check: train & val must contain ZERO frozen_v2_checkpoint predictions!
    tr_va = df[df["meta_split"].isin(["train", "val"])]
    oof_only = True
    for s in ("sp_01", "sp_02", "sp_03", "sp_04", "sp_05"):
        provs = set(tr_va[f"{s}_provenance"].unique())
        if "frozen_v2_checkpoint" in provs or "none" in provs:
            oof_only = False
    checks["train_val_strictly_oof_no_frozen_leakage"] = oof_only

    # 4. Test & final_holdout must use frozen_v2_checkpoint only
    te_ho = df[df["meta_split"].isin(["test", "final_holdout"])]
    frozen_only = True
    for s in ("sp_01", "sp_02", "sp_03", "sp_04", "sp_05"):
        provs = set(te_ho[f"{s}_provenance"].unique())
        if provs != {"frozen_v2_checkpoint"}:
            frozen_only = False
    checks["test_holdout_strictly_frozen_v2"] = frozen_only

    # 5. Quant status check (fail closed when absent, authentic finite check when active)
    active = df[df["meta_split"].isin(["train", "val", "test", "final_holdout"])]
    any_q_valid = any(bool(df[f"qp_0{i}_valid"].any()) for i in range(1, 5))
    mode = "FULL_HYBRID" if any_q_valid else "ML_ONLY_DIAGNOSTIC"
    if not any_q_valid:
        checks["quant_experts_not_fabricated"] = True
    else:
        q_finite = all(
            bool(active[f"qp_0{i}_valid"].any()) and bool(np.isfinite(active[f"qp_0{i}_dir_score"]).all())
            for i in range(1, 5)
        )
        checks["quant_experts_authentic_and_finite"] = q_finite

    # 6. ML V2 outputs finite & valid on all active splits
    checks["ml_v2_all_valid_and_finite"] = all(
        bool(active[f"sp_0{i}_valid"].all()) and bool(np.isfinite(active[f"sp_0{i}_dir_score"]).all())
        for i in range(1, 5)
    ) and bool(active["sp_05_valid"].all())

    # 7. Causal trailing return shifted >= 2 bars (first row of each symbol must be 0.0)
    first_rows = df.groupby("symbol", sort=False).first()
    trail_keys = [f"sp_0{i}" for i in range(1, 5)]
    if mode == "FULL_HYBRID" and "causal_trail_ret_20_qp_01" in df.columns:
        trail_keys = [f"qp_0{i}" for i in range(1, 5)] + trail_keys
    checks["causal_trail_ret_zero_at_start"] = all(
        bool((first_rows[f"causal_trail_ret_20_{k}"] == 0.0).all()) for k in trail_keys
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "rows_total": int(len(df)),
        "rows_active_splits": int(len(active)),
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    if write_report:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Dataset Validation:", json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rep = validate_experience_dataset()
    if not rep["all_passed"]:
        raise SystemExit(1)

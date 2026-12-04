# G3 — STRATYN Specialist Adapters & Performance Optimization

- **Implementation:** [stratyn_adapters.py](file:///D:/06_MetaRL/integration/stratyn_adapters.py)
  - `QuantCandidateAdapter`: Wraps `QP-01..QP-04` (`1d` horizon; eligibility `QP-02=ELIGIBLE`, `QP-04=RESTRICTED`, `QP-01/03=EXCLUDED`).
  - `MLCandidateAdapter`: Wraps `SP-01..SP-04` (`5d`/`10d`/`20d` native horizons; `SP-02/03=ELIGIBLE`, `SP-01=INVESTIGATE`, `SP-04=EXCLUDED`).
  - `RiskIntelligenceAdapter`: Wraps `SP-05` (`RiskAssessment`, strictly non-directional: `LOW | ELEVATED | HIGH | UNAVAILABLE`).
  - `CandidateSelectorPort`: Versioned protocol for future strategy selection.
- **G3.5 Slow-Path Optimization:** `compute_fast_causal_trail_ret_20()` delegates directly to `compute_causal_trail_ret_20_at_last()` (`oof_experience_generator.py`), achieving **exact `< 1e-6` parity** vs. `hybrid_experience_eval30.parquet` in `3.04ms` p50 (vs. `~28–31s` slow path when `expert_dir_history=None`).
- **Status:** **PASS**

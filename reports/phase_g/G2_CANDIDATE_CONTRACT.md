# G2 — Common Candidate Contract

- **Implementation:** [candidate_contract.py](file:///D:/06_MetaRL/integration/candidate_contract.py) (`CandidateSignal`, `SCHEMA_VERSION = "1.0.0"`).
- **Required Fields:** `candidate_id`, `source_type` (`quant | ml_v2 | market_lab`), `strategy_id`, `model_version`, `symbol` (uppercase regex-validated), `signal_timestamp` (UTC), `data_timestamp` (UTC, `<= signal_timestamp`), `direction` (`-1 | 0 | 1`), `prediction_horizon` (`1d | 5d | 10d | 20d | exit_driven`), `validity`, `provenance`.
- **Optional Fields (`None` preserved — never converted to `0.0`):** `signal_strength` (`[-1, 1]`), `expected_return`, `confidence` (`[0, 1]`), `uncertainty` (`[0, 1]`), `holding_period` (`>= 1`), `stop_price` (`> 0`), `required_features`, `evaluation_status`.
- **Serialization & Staleness:** Deterministic sorted-key JSON (`to_deterministic_json()` / `from_json()`), `is_stale(reference_time, max_age_seconds)`.
- **Tests:** `TestG71CandidateContract` in `integration/tests/test_phase_g_integration.py` — **PASS**.
